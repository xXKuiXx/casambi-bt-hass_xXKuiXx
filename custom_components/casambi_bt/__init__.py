"""The Casambi Bluetooth integration."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterable
import contextlib
import logging
from pathlib import Path
from typing import Any, Final

from CasambiBt import Casambi, Group, Scene, Unit, UnitControlType
from CasambiBt.errors import AuthenticationError, BluetoothError, NetworkNotFoundError

from homeassistant.components import bluetooth
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_ADDRESS, CONF_PASSWORD
from homeassistant.core import HomeAssistant, callback
from homeassistant.exceptions import (
    ConfigEntryAuthFailed,
    ConfigEntryError,
    ConfigEntryNotReady,
)
from homeassistant.helpers.httpx_client import get_async_client

from .const import DOMAIN, PLATFORMS

_LOGGER: Final = logging.getLogger(__name__)

INITIAL_CONNECT_TIMEOUT_S: Final = 30.0
RECONNECT_TIMEOUT_S: Final = 20.0
DISCONNECT_TIMEOUT_S: Final = 10.0
RECONNECT_DELAYS_S: Final[tuple[int, ...]] = (30, 60, 120, 300)


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Casambi Bluetooth from a config entry."""
    api = CasambiApi(hass, entry, entry.data[CONF_ADDRESS], entry.data[CONF_PASSWORD])
    await api.connect()
    hass.data.setdefault(DOMAIN, {})[entry.entry_id] = api

    await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)

    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)

    casa_api: CasambiApi = hass.data[DOMAIN][entry.entry_id]
    await casa_api.disconnect()

    if unload_ok:
        hass.data[DOMAIN].pop(entry.entry_id)

    return unload_ok


def get_cache_dir(hass: HomeAssistant) -> Path:
    """Return the cache dir that should be used by CasambiBt."""
    conf_path = Path(hass.config.config_dir)
    return conf_path / ".storage" / DOMAIN


class CasambiApi:
    """Defines a Casambi API."""

    def __init__(
        self,
        hass: HomeAssistant,
        conf_entry: ConfigEntry,
        address: str,
        password: str,
    ) -> None:
        """Initialize a Casambi API."""

        self.hass = hass
        self.conf_entry = conf_entry
        self.address = address
        self.password = password
        self.casa: Casambi = Casambi(get_async_client(hass), get_cache_dir(hass))

        self._callback_map: dict[int, list[Callable[[Unit], None]]] = {}
        self._cancel_bluetooth_callback: Callable[[], None] | None = None
        self._reconnect_lock = asyncio.Lock()
        self._reconnect_task: asyncio.Task[None] | None = None
        self._unloading = False
        self._first_disconnect = True

    def _register_bluetooth_callback(self) -> None:
        self._cancel_bluetooth_callback = bluetooth.async_register_callback(
            self.hass,
            self._bluetooth_callback,
            {"address": self.address, "connectable": True},
            bluetooth.BluetoothScanningMode.ACTIVE,
        )

    async def connect(self, *, timeout_s: float = INITIAL_CONNECT_TIMEOUT_S) -> None:
        """Connect to the Casambi network."""
        try:
            device = bluetooth.async_ble_device_from_address(
                self.hass, self.address, connectable=True
            )
            if not device:
                raise NetworkNotFoundError  # noqa: TRY301

            self.casa.registerDisconnectCallback(self._casa_disconnect)
            self.casa.registerUnitChangedHandler(self._unit_changed_handler)

            async with asyncio.timeout(timeout_s):
                await self.casa.connect(device, self.password)
            self._first_disconnect = True
        except TimeoutError as err:
            raise ConfigEntryNotReady(
                f"Timed out connecting to network {self.address}"
            ) from err
        except BluetoothError as err:
            raise ConfigEntryNotReady("Failed to use bluetooth") from err
        except NetworkNotFoundError as err:
            raise ConfigEntryNotReady(
                f"Network with address {self.address} wasn't found"
            ) from err
        except AuthenticationError as err:
            raise ConfigEntryAuthFailed(
                f"Failed to authenticate to network {self.address}"
            ) from err
        except Exception as err:  # pylint: disable=broad-except
            raise ConfigEntryError(
                f"Unexpected error creating network {self.address}"
            ) from err

        # Only register bluetooth callback after connection.
        # Otherwise we get an immediate callback and attempt two connections at once.
        if not self._cancel_bluetooth_callback:
            self._register_bluetooth_callback()

    @property
    def available(self) -> bool:
        """Return True if the controller is available."""
        return self.casa.connected

    def get_units(
        self, control_types: list[UnitControlType] | None = None
    ) -> Iterable[Unit]:
        """Return all units in the network optionally filtered by control type."""

        if not control_types:
            return self.casa.units

        return filter(
            lambda u: any(uc.type in control_types for uc in u.unitType.controls),  # type: ignore[arg-type]
            self.casa.units,
        )

    def get_groups(self) -> Iterable[Group]:
        """Return all groups in the network."""

        return self.casa.groups

    def get_scenes(self) -> Iterable[Scene]:
        """Return all scenes in the network."""

        return self.casa.scenes

    async def disconnect(self) -> None:
        """Disconnects from the controller and disables automatic reconnect."""
        self._unloading = True
        if self._cancel_bluetooth_callback is not None:
            self._cancel_bluetooth_callback()
            self._cancel_bluetooth_callback = None

        if self._reconnect_task is not None and not self._reconnect_task.done():
            self._reconnect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._reconnect_task
        self._reconnect_task = None

        # This needs to happen before we disconnect.
        # We don't want to be informed about disconnects initiated by us.
        self.casa.unregisterDisconnectCallback(self._casa_disconnect)
        self.casa.unregisterUnitChangedHandler(self._unit_changed_handler)

        try:
            async with asyncio.timeout(DISCONNECT_TIMEOUT_S):
                async with self._reconnect_lock:
                    await self.casa.disconnect()
        except TimeoutError:
            _LOGGER.warning("Timed out while disconnecting from %s.", self.address)
        except Exception:
            _LOGGER.exception("Error during disconnect.")

    def _schedule_reconnect(self, coro: Callable[[], Any], name: str) -> None:
        if self._unloading:
            return
        if self._reconnect_task is not None and not self._reconnect_task.done():
            return
        self._reconnect_task = self.conf_entry.async_create_background_task(
            self.hass, coro(), name
        )

    @callback
    def _casa_disconnect(self) -> None:
        if self._unloading:
            return
        self._first_disconnect = False
        self._schedule_reconnect(self._delayed_reconnect, "Delayed reconnect")

    async def _delayed_reconnect(self) -> None:
        idx = 0
        while not self._unloading and not self.casa.connected:
            delay = RECONNECT_DELAYS_S[min(idx, len(RECONNECT_DELAYS_S) - 1)]
            idx += 1
            await asyncio.sleep(delay)

            if self._unloading or self.casa.connected:
                return

            _LOGGER.debug("Starting delayed reconnect (attempt %i).", idx)
            device = bluetooth.async_ble_device_from_address(
                self.hass, self.address, connectable=True
            )
            if device is None:
                _LOGGER.debug(
                    "Skipping reconnect: device %s not visible.", self.address
                )
                return

            if await self.try_reconnect():
                return

    async def try_reconnect(self) -> bool:
        """Attempt to reconnect to the Casambi network with bounded timeouts."""
        if self._unloading or self._reconnect_lock.locked():
            return False

        async with self._reconnect_lock:
            if self._unloading or self.casa.connected:
                return self.casa.connected

            with contextlib.suppress(AttributeError, TimeoutError):
                async with asyncio.timeout(DISCONNECT_TIMEOUT_S):
                    await self.casa.disconnect()

            try:
                await self.connect(timeout_s=RECONNECT_TIMEOUT_S)
            except (ConfigEntryNotReady, ConfigEntryError, BluetoothError) as err:
                _LOGGER.debug("Casambi reconnect failed: %s", err)
                return False
            return True

    def register_unit_updates(self, unit: Unit, c: Callable[[Unit], None]) -> None:
        """Register a callback for unit updates.

        :param unit: The unit for which changes should be reported.
        :param c: The callback.
        """
        self._callback_map.setdefault(unit.deviceId, []).append(c)

    def unregister_unit_updates(self, unit: Unit, c: Callable[[Unit], None]) -> None:
        """Unregister a callback for unit updates.

        :param unit: The unit for which changes should no longer be reported.
        :param c: The callback.
        """
        self._callback_map[unit.deviceId].remove(c)

    @callback
    def _unit_changed_handler(self, unit: Unit) -> None:
        if unit.deviceId not in self._callback_map:
            return
        for c in self._callback_map[unit.deviceId]:
            c(unit)

    @callback
    def _bluetooth_callback(
        self,
        service_info: bluetooth.BluetoothServiceInfoBleak,
        _change: bluetooth.BluetoothChange,
    ) -> None:
        if (
            not self._unloading
            and not self.casa.connected
            and service_info.connectable
        ):
            self._schedule_reconnect(self.try_reconnect, "Reconnect")
