"""Optional Windows BLE integration check. No pairing and no calibration writes."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"build/phase4/ble"))
from bleak import BleakClient,BleakScanner


def uuid(i):
    return f"7e0a000{i}-5c1b-4d8e-9a57-74656467650a"


async def main():
    device=await BleakScanner.find_device_by_filter(
        lambda d,ad: uuid(1) in ad.service_uuids and (ad.local_name or d.name)=="TEdge-Glove",
        timeout=15,scanning_mode="active")
    if not device:
        raise RuntimeError("Glove not advertised")
    packets=[]
    events=bytearray()
    def raw(ch,buf):
        if len(buf)==146 and buf[:2]==b"\x01\x04":
            packets.append(int.from_bytes(buf[2:6],"little"))
    def event(ch,buf):
        events.extend(buf)
    async with BleakClient(device,timeout=15,winrt={"use_cached_services":False}) as client:
        info=await client.read_gatt_char(uuid(3))
        print(info.decode())
        assert b"INFO,fw=7," in info
        await client.start_notify(uuid(2),raw)
        await client.start_notify(uuid(5),event)
        await client.write_gatt_char(uuid(4),b"STATUS\n",response=True)
        await asyncio.sleep(1)
        await client.write_gatt_char(uuid(4),b"TEST\n",response=True)
        await asyncio.sleep(4)
        print(events.decode())
        gaps=sum(b-a-4 for a,b in zip(packets,packets[1:]))
        print("valid packets",len(packets),"frames",4*len(packets),"gaps",gaps)
        assert len(packets)>100 and not gaps and b"E,STATE," in events and b",PASS" in events


if __name__=="__main__":
    asyncio.run(main())
