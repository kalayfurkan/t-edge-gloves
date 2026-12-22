// GloveStream v6 — raw sensor stream for diagnostics and recording, over USB and Bluetooth LE.
//
// v6 changes (vs v4; v5 was never committed, its source is not in this repo):
//   * Bluetooth LE next to USB. Same device name, UUIDs and packet layout as v5, so v5 clients keep working.
//     v5's optional Wi-Fi mode is not included.
//   * A sensor chip that does not answer at power-up is retried (bus cleared first, then every 2 s while streaming):
//     after a reset in the middle of an I2C message a chip can hold the bus and miss the first question.
//   * The board never waits for USB: on battery (no USB host) or with a full USB buffer the line is skipped.
//
// v4 changes (vs v3):
//   * 0x49 (thumb, ADS1115) range +/-4.096 V (was +/-2.048 V): the thumb reached 2.014 V with the hand open,
//     34 mV below the old limit. Step 125 uV (was 62.5 uV). 0x48 stays at +/-2.048 V (1 mV/step).
//     Values are still integer microvolts, so recordings stay comparable; rate unchanged (125 Hz).
//
// v3 changes (vs v2):
//   * ADC range +/-2.048 V (was +/-4.096 V): twice the counts per mV (flex nodes stay below ~1.5 V).
//   * ADCs (measured 19 Dec 2026): 0x48 = 12-bit ADS1015, 0x49 = 16-bit ADS1115. Both read on the same
//     16-bit scale (ADS1015 is left-justified). The 1.35 ms per-channel wait suits an ADS1115 and is
//     merely longer than an ADS1015 needs; frame rate 125 Hz.
//   * flags bit5 = an ADC input hit full scale.
//
// The firmware does no filtering or normalization: it reads the 5 used ADC inputs
// (AIN0..3 on 0x48, AIN0 on 0x49) as raw single-ended voltages and streams them at a
// fixed rate (see kFramePeriodUs). Finger mapping, filtering and calibration live in Python, so a
// wrong mapping or a dead channel shows up in the data instead of being hidden.
//
// At boot each ADC must ACK its address; one test conversion is timed and printed on its CHIP line.
//
// Serial lines (115200 baud):
//   INFO,fw=6,adcA=0x48:<ADS1015|NONE>,adcB=0x49:<ADS1115|NONE>,bno=<0|1>,bnoAddr=0x..,rateHz=<n>,fsV=2.048,fsVB=4.096,ble=<0|1>
//     (fsV = 0x48 full scale, fsVB = 0x49 full scale, ble = a Bluetooth client is connected)
//   CHIP,<0xAddr>,<ADS1015|ADS1115|NONE>,conv_us=<us>,err=<code>
//   D,seq,t_ms,a0,a1,a2,a3,b0,b1,b2,b3,ax,ay,az,qw,qx,qy,qz,SGAM,flags,busy_us
//     a* = 0x48 AIN0..3 (+/-2.048 V), b* = 0x49 AIN0..3 (+/-4.096 V), integer microvolts (-999999 = read failed
//     or not read: only B0 is read on 0x49, B1..B3 are always -999999)
//     IMU: quaternion and linear accel each refresh at 50 Hz, repeated in between.
//     flags: bit0 adcA missing, bit1 adcB missing, bit2 BNO missing,
//            bit3 frame started late (> half a period), bit4 an ADC read failed, bit5 ADC at full scale
// Commands: 'i' -> reprint INFO + CHIP lines.
//
// Bluetooth LE: device "TEdge-Glove", service 7e0a0001-5c1b-4d8e-9a57-74656467650a, no pairing, one client.
//   7e0a0003-... read   : the INFO and CHIP lines as text
//   7e0a0002-... notify : data packets, little endian, 4 frames each (about 31 packets/s):
//     u8 version (1), u8 frames n, u32 seq of the first frame, u32 t_ms of the first frame, then n x 34 bytes:
//       u8     ms after the packet's t_ms
//       i24 x5 microvolts a0, a1, a2, a3, b0 (-999999 = read failed)
//       i16 x3 linear acceleration, 0.01 m/s^2
//       i16 x4 quaternion w, x, y, z, 1/16384
//       u8     SGAM calibration, 2 bits each (S in the top bits)
//       u8     flags (as in the D line)
//       u16    busy_us
//     The client needs an MTU of at least 149; Windows, Chrome and Edge negotiate 247 or more by themselves.

// Frame period in us: 0 = default 8000 us (125 Hz).
#ifndef FRAME_US
#define FRAME_US 0
#endif

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_BNO055.h>
#include <BLEDevice.h>
#include <BLEServer.h>
#if defined(CONFIG_BLUEDROID_ENABLED)
#include <BLE2902.h>
#endif

constexpr int kSdaPin = 7;
constexpr int kSclPin = 6;
constexpr uint32_t kFramePeriodUs = FRAME_US ? FRAME_US : 8000;
// Fixed conversion wait instead of polling (polling costs an I2C read each time).
// Measured from the END of the config write, with ~15% margin for the chip's +/-10% clock.
constexpr uint32_t kConvWaitAUs = 1350;   // ADS1115 @ 860 SPS: 1163 us nominal (ADS1015 @ 3300 SPS: 303 us)
constexpr uint8_t kStreamDr = 0x7;        // data-rate code 0x7 = 860 SPS (ADS1115) / 3300 SPS (ADS1015)
// 0x49 runs in CONTINUOUS mode on B0 at 860 SPS: it converts nonstop on its own,
// and each frame simply reads the newest result (no waiting).
constexpr uint32_t kImuPeriodUs = 10000;  // BNO055 fusion output is 100 Hz
constexpr int32_t kReadFailUv = -999999;

struct Adc {
  uint8_t addr;
  uint8_t pga;           // PGA code: 1 = +/-4.096 V, 2 = +/-2.048 V
  int32_t uvPer16;       // microvolts per 16 counts of the 16-bit register (2.048 V: 1000, 4.096 V: 2000)
  bool present;
  uint32_t probeConvUs;
  uint8_t probeErr;  // 0 ok, 1..5 Wire error on address ACK, 100 config write failed, 101 no conversion
};

Adc adcA = {0x48, 2, 1000, false, 0, 0};   // fingers 2-5: +/-2.048 V, 1 mV/step (12-bit)
Adc adcB = {0x49, 1, 2000, false, 0, 0};   // thumb: +/-4.096 V, 125 uV/step (16-bit)

Adafruit_BNO055 bno(55, 0x28, &Wire);
bool bnoReady = false;
uint8_t bnoAddr = 0;

uint32_t seq = 0;
uint32_t nextFrameUs = 0;

// ---------------------------------------------------------------------------
// Minimal ADS1x15 register access
// ---------------------------------------------------------------------------
static bool writeReg(uint8_t addr, uint8_t reg, uint16_t v) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  Wire.write(static_cast<uint8_t>(v >> 8));
  Wire.write(static_cast<uint8_t>(v & 0xFF));
  return Wire.endTransmission() == 0;
}

static bool readReg(uint8_t addr, uint8_t reg, uint16_t& v) {
  Wire.beginTransmission(addr);
  Wire.write(reg);
  if (Wire.endTransmission() != 0) return false;
  if (Wire.requestFrom(addr, static_cast<uint8_t>(2)) != 2) return false;
  const uint8_t hi = Wire.read();
  const uint8_t lo = Wire.read();
  v = static_cast<uint16_t>((hi << 8) | lo);
  return true;
}

// Config: start single-shot, AINch vs GND, PGA per chip, single-shot mode, comparator off.
static uint16_t configWord(const Adc& a, uint8_t ch, uint8_t dr) {
  return 0x8000 | (static_cast<uint16_t>(4 + ch) << 12) | (static_cast<uint16_t>(a.pga & 0x7) << 9) | (1u << 8) |
         (static_cast<uint16_t>(dr & 0x7) << 5) | 0x0003;
}

static bool startConv(const Adc& a, uint8_t ch, uint8_t dr) {
  return writeReg(a.addr, 0x01, configWord(a, ch, dr));
}

// Poll OS bit until the conversion is done.
static bool waitConv(const Adc& a, uint32_t timeoutUs) {
  const uint32_t t0 = micros();
  uint16_t cfg = 0;
  while (micros() - t0 < timeoutUs) {
    if (readReg(a.addr, 0x01, cfg) && (cfg & 0x8000)) return true;
  }
  return false;
}

static bool g_saturated = false;
static int32_t regToUv(const Adc& a, uint16_t reg) {
  const int16_t s = static_cast<int16_t>(reg);
  if (s >= 32752 || s <= -32768) g_saturated = true;      // within 16 counts (one ADS1015 step) of full scale
  return static_cast<int32_t>(s) * a.uvPer16 / 16;        // 62.5 uV/count at 2.048 V, 125 uV/count at 4.096 V
}

// ---------------------------------------------------------------------------
// Boot check: the ADC must ACK its address. One timed test conversion is a health
// cross-check printed on the CHIP line; it does not decide whether the ADC is used.
// ---------------------------------------------------------------------------
static void probeAdc(Adc& a, uint8_t tries) {
  for (uint8_t k = 0; k < tries; ++k) {
    if (k) delay(20);
    Wire.beginTransmission(a.addr);
    a.probeErr = Wire.endTransmission();
    a.present = (a.probeErr == 0);
    if (a.present) break;
  }
  if (!a.present) return;  // nothing ACKs at this address

  // The chip keeps its settings across an ESP32 reset. If an earlier run left it in
  // continuous mode, stop it first (single-shot, no start) and let any conversion finish.
  writeReg(a.addr, 0x01, configWord(a, 0, kStreamDr) & ~0x8000);
  delay(5);

  const uint32_t t0 = micros();
  if (!startConv(a, 0, kStreamDr)) { a.probeErr = 100; return; }
  if (!waitConv(a, 20000)) { a.probeErr = 101; return; }
  a.probeConvUs = micros() - t0;
}

// B0 on 0x49 converts continuously at 860 SPS (MODE bit cleared), +/-4.096 V.
static void startThumbStream() {
  if (adcB.present) writeReg(adcB.addr, 0x01, configWord(adcB, 0, kStreamDr) & ~(1u << 8));
}

// Frees SDA if a chip was cut off in the middle of a message: up to 9 clock pulses, then a stop condition.
static void clearI2cBus() {
  pinMode(kSdaPin, INPUT_PULLUP);
  pinMode(kSclPin, OUTPUT_OPEN_DRAIN);
  for (uint8_t i = 0; i < 9; ++i) {
    digitalWrite(kSclPin, LOW); delayMicroseconds(10);
    digitalWrite(kSclPin, HIGH); delayMicroseconds(10);
  }
  pinMode(kSdaPin, OUTPUT_OPEN_DRAIN);
  digitalWrite(kSdaPin, LOW); delayMicroseconds(10);
  digitalWrite(kSdaPin, HIGH); delayMicroseconds(10);
}

static const char* chipName(const Adc& a) { return a.present ? (a.addr == 0x48 ? "ADS1015" : "ADS1115") : "NONE"; }

static bool initBno(uint8_t addr) {
  bno = Adafruit_BNO055(55, addr, &Wire);
  if (!bno.begin()) return false;
  delay(20);
  bno.setExtCrystalUse(true);
  bnoAddr = addr;
  return true;
}

// ---------------------------------------------------------------------------
// Outputs: USB serial and Bluetooth LE
// ---------------------------------------------------------------------------
static volatile bool g_bleConnected = false;

// USB: whole lines only, and never wait. Without a USB host (battery) nothing is written.
static void usbWrite(const char* text, size_t len) {
  if (Serial && Serial.availableForWrite() >= static_cast<int>(len)) Serial.write(reinterpret_cast<const uint8_t*>(text), len);
}

static size_t infoText(char* out, size_t size) {
  size_t n = snprintf(out, size,
      "INFO,fw=6,adcA=0x%02X:%s,adcB=0x%02X:%s,bno=%d,bnoAddr=0x%02X,rateHz=%lu,fsV=2.048,fsVB=4.096,ble=%d\n",
      adcA.addr, chipName(adcA), adcB.addr, chipName(adcB), bnoReady ? 1 : 0, bnoAddr,
      static_cast<unsigned long>(1000000 / kFramePeriodUs), g_bleConnected ? 1 : 0);
  const Adc* adcs[2] = {&adcA, &adcB};
  for (const Adc* a : adcs) {
    n += snprintf(out + n, size - n, "CHIP,0x%02X,%s,conv_us=%lu,err=%u\n", a->addr, chipName(*a),
                  static_cast<unsigned long>(a->probeConvUs), a->probeErr);
  }
  return n;
}

static void printInfo() {
  char text[400];
  usbWrite(text, infoText(text, sizeof(text)));
}

constexpr char kBleName[] = "TEdge-Glove";
constexpr char kBleService[] = "7e0a0001-5c1b-4d8e-9a57-74656467650a";
constexpr char kBleData[]    = "7e0a0002-5c1b-4d8e-9a57-74656467650a";
constexpr char kBleInfo[]    = "7e0a0003-5c1b-4d8e-9a57-74656467650a";
constexpr size_t kBleFrames = 4, kBleHeader = 10, kBleFrameBytes = 34;

static BLEServer* g_bleServer = nullptr;
static BLECharacteristic* g_bleDataChar = nullptr;
static BLECharacteristic* g_bleInfoChar = nullptr;
static uint8_t g_pkt[kBleHeader + kBleFrames * kBleFrameBytes];
static size_t g_pktFrames = 0;      // only touched from loop()

static void setBleInfo() {
  char text[400];
  const size_t n = infoText(text, sizeof(text));
  g_bleInfoChar->setValue(reinterpret_cast<const uint8_t*>(text), n);
}

class GloveServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer*) override { g_bleConnected = true; setBleInfo(); }
  void onDisconnect(BLEServer*) override {
    g_bleConnected = false;
    setBleInfo();
    BLEDevice::startAdvertising();   // so the PC can reconnect without a reset
  }
};

static void startBle() {
  BLEDevice::init(kBleName);
  BLEDevice::setMTU(247);
  g_bleServer = BLEDevice::createServer();
  g_bleServer->setCallbacks(new GloveServerCallbacks());
  BLEService* service = g_bleServer->createService(kBleService);
  g_bleDataChar = service->createCharacteristic(kBleData, BLECharacteristic::PROPERTY_NOTIFY);
#if defined(CONFIG_BLUEDROID_ENABLED)
  g_bleDataChar->addDescriptor(new BLE2902());   // NimBLE adds this descriptor itself
#endif
  g_bleInfoChar = service->createCharacteristic(kBleInfo, BLECharacteristic::PROPERTY_READ);
  setBleInfo();
  service->start();
  BLEAdvertising* adv = BLEDevice::getAdvertising();
  adv->addServiceUUID(kBleService);
  adv->setScanResponse(true);                    // the name does not fit next to the 128-bit UUID
  BLEDevice::startAdvertising();
}

static void put(uint8_t*& p, uint32_t v, size_t bytes) {
  for (size_t i = 0; i < bytes; ++i) *p++ = static_cast<uint8_t>(v >> (8 * i));
}
static int16_t toI16(float v) { return static_cast<int16_t>(constrain(lroundf(v), -32768L, 32767L)); }

// Adds one frame to the Bluetooth packet and sends it when it is full.
static void bleFrame(uint32_t frameSeq, uint32_t tMs, const int32_t uvA[4], int32_t uvB0, const float acc[3],
                     const float quat[4], uint8_t sgam, uint16_t flags, uint32_t busyUs) {
  static uint32_t t0 = 0;
  if (!g_bleConnected) { g_pktFrames = 0; return; }
  if (g_pktFrames == 0) {
    uint8_t* h = g_pkt;
    put(h, 1, 1); put(h, kBleFrames, 1); put(h, frameSeq, 4); put(h, tMs, 4);
    t0 = tMs;
  }
  uint8_t* p = g_pkt + kBleHeader + g_pktFrames * kBleFrameBytes;
  put(p, min<uint32_t>(tMs - t0, 255), 1);
  for (uint8_t i = 0; i < 4; ++i) put(p, static_cast<uint32_t>(uvA[i]), 3);
  put(p, static_cast<uint32_t>(uvB0), 3);
  for (uint8_t i = 0; i < 3; ++i) put(p, static_cast<uint16_t>(toI16(acc[i] * 100.0f)), 2);
  for (uint8_t i = 0; i < 4; ++i) put(p, static_cast<uint16_t>(toI16(quat[i] * 16384.0f)), 2);
  put(p, sgam, 1);
  put(p, flags, 1);
  put(p, min<uint32_t>(busyUs, 65535), 2);
  if (++g_pktFrames < kBleFrames) return;
  g_pktFrames = 0;
  g_bleDataChar->setValue(g_pkt, sizeof(g_pkt));
  g_bleDataChar->notify();
}

static bool readConv(const Adc& a, int32_t& uv) {
  uint16_t reg = 0;
  if (!readReg(a.addr, 0x00, reg)) return false;
  uv = regToUv(a, reg);
  return true;
}

// Reads A0..A3 (0x48) one after another (single-shot, 860 SPS), then B0's newest sample.
static bool readAllInputs(int32_t uvA[4], int32_t uvB[4]) {
  bool ok = true;
  for (uint8_t ch = 0; ch < 4; ++ch) uvA[ch] = uvB[ch] = kReadFailUv;

  if (adcA.present) {
    for (uint8_t ch = 0; ch < 4; ++ch) {
      if (!startConv(adcA, ch, kStreamDr)) { ok = false; continue; }
      const uint32_t t = micros();
      // Point at the conversion register WHILE converting, so afterwards only a 2-byte read is left.
      Wire.beginTransmission(adcA.addr);
      Wire.write(static_cast<uint8_t>(0x00));
      const bool ptrOk = Wire.endTransmission() == 0;
      while (micros() - t < kConvWaitAUs) {}
      uint16_t reg = 0;
      if (ptrOk && Wire.requestFrom(adcA.addr, static_cast<uint8_t>(2)) == 2) {
        reg = static_cast<uint16_t>(Wire.read() << 8);
        reg |= Wire.read();
        uvA[ch] = regToUv(adcA, reg);
      } else {
        ok = false;
      }
    }
  }
  if (adcB.present && !readConv(adcB, uvB[0])) ok = false;   // newest continuous sample
  return ok;
}

void setup() {
  Serial.setTxBufferSize(16384);  // about 0.9 s of lines, so short pauses on the PC side lose nothing
  Serial.setTxTimeoutMs(0);
  Serial.begin(115200);
  const uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 2000) delay(10);

  clearI2cBus();
  Wire.begin(kSdaPin, kSclPin);
  Wire.setClock(100000);
  Wire.setTimeOut(50);

  probeAdc(adcA, 10);
  probeAdc(adcB, 10);
  bnoReady = initBno(0x28) || initBno(0x29);
  // Stream at 400 kHz: 100 kHz is far too slow for 125 Hz frames.
  Wire.setClock(400000);

  startThumbStream();

  startBle();
  printInfo();
  nextFrameUs = micros();
}

void loop() {
  while (Serial.available() > 0) {
    const char cmd = static_cast<char>(Serial.read());
    if (cmd == 'i' || cmd == 'I') printInfo();
  }

  static uint32_t lastRetryMs = 0;
  if ((!adcA.present || !adcB.present) && millis() - lastRetryMs >= 2000) {
    lastRetryMs = millis();
    const bool hadThumb = adcB.present;
    if (!adcA.present) probeAdc(adcA, 1);
    if (!adcB.present) probeAdc(adcB, 1);
    if (!hadThumb) startThumbStream();
    setBleInfo();
  }

  const uint32_t nowUs = micros();
  if (static_cast<int32_t>(nowUs - nextFrameUs) < 0) return;
  const uint32_t frameStart = millis();
  uint16_t flags = 0;
  if (nowUs - nextFrameUs > kFramePeriodUs / 2) flags |= (1u << 3);
  nextFrameUs += kFramePeriodUs;
  // A slow frame is caught up by the next ones; only resync after a long stall.
  if (static_cast<int32_t>(nowUs - nextFrameUs) > static_cast<int32_t>(4 * kFramePeriodUs)) nextFrameUs = nowUs + kFramePeriodUs;

  const uint32_t busyStart = micros();
  int32_t uvA[4], uvB[4];
  g_saturated = false;
  if (!readAllInputs(uvA, uvB)) flags |= (1u << 4);
  if (g_saturated) flags |= (1u << 5);
  if (!adcA.present) flags |= (1u << 0);
  if (!adcB.present) flags |= (1u << 1);

  static float ax = 0, ay = 0, az = 0, qw = 1, qx = 0, qy = 0, qz = 0;
  static uint8_t calSys = 0, calGyro = 0, calAccel = 0, calMag = 0;
  static uint32_t lastImuUs = 0;
  // BNO055 reads are slow (clock stretching), so do ONE small read per 10 ms slot:
  // quaternion and linear acceleration alternate (50 Hz each), calibration once a second.
  static uint8_t imuTurn = 0;
  if (bnoReady && micros() - lastImuUs >= kImuPeriodUs) {
    lastImuUs = micros();
    if (imuTurn % 100 == 99) {
      bno.getCalibration(&calSys, &calGyro, &calAccel, &calMag);
    } else if (imuTurn % 2 == 0) {
      imu::Quaternion q = bno.getQuat();
      qw = q.w(); qx = q.x(); qy = q.y(); qz = q.z();
    } else {
      imu::Vector<3> lin = bno.getVector(Adafruit_BNO055::VECTOR_LINEARACCEL);
      ax = lin.x(); ay = lin.y(); az = lin.z();
    }
    ++imuTurn;
  }
  if (!bnoReady) flags |= (1u << 2);
  const uint32_t busyUs = micros() - busyStart;

  char line[256];
  const int len = snprintf(line, sizeof(line),
      "D,%lu,%lu,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.4f,%u%u%u%u,%u,%lu\n",
      static_cast<unsigned long>(seq), static_cast<unsigned long>(frameStart),
      static_cast<long>(uvA[0]), static_cast<long>(uvA[1]), static_cast<long>(uvA[2]), static_cast<long>(uvA[3]),
      static_cast<long>(uvB[0]), static_cast<long>(uvB[1]), static_cast<long>(uvB[2]), static_cast<long>(uvB[3]),
      ax, ay, az, qw, qx, qy, qz, calSys, calGyro, calAccel, calMag,
      static_cast<unsigned>(flags), static_cast<unsigned long>(busyUs));
  if (len > 0 && len < static_cast<int>(sizeof(line))) usbWrite(line, len);

  const float acc[3] = {ax, ay, az}, quat[4] = {qw, qx, qy, qz};
  bleFrame(seq, frameStart, uvA, uvB[0], acc, quat,
           static_cast<uint8_t>((calSys & 3) << 6 | (calGyro & 3) << 4 | (calAccel & 3) << 2 | (calMag & 3)), flags, busyUs);
  ++seq;
}
