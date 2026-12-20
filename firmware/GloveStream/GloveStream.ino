// GloveStream v4 — raw sensor stream for diagnostics and recording.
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
//   INFO,fw=4,adcA=0x48:<ADS1015|NONE>,adcB=0x49:<ADS1115|NONE>,bno=<0|1>,bnoAddr=0x..,rateHz=<n>,fsV=2.048,fsVB=4.096
//     (fsV = 0x48 full scale, fsVB = 0x49 full scale)
//   CHIP,<0xAddr>,<ADS1015|ADS1115|NONE>,conv_us=<us>,err=<code>
//   D,seq,t_ms,a0,a1,a2,a3,b0,b1,b2,b3,ax,ay,az,qw,qx,qy,qz,SGAM,flags,busy_us
//     a* = 0x48 AIN0..3 (+/-2.048 V), b* = 0x49 AIN0..3 (+/-4.096 V), integer microvolts (-999999 = read failed
//     or not read: only B0 is read on 0x49, B1..B3 are always -999999)
//     IMU: quaternion and linear accel each refresh at 50 Hz, repeated in between.
//     flags: bit0 adcA missing, bit1 adcB missing, bit2 BNO missing,
//            bit3 frame started late (> half a period), bit4 an ADC read failed, bit5 ADC at full scale
// Commands: 'i' -> reprint INFO + CHIP lines.

// Frame period in us: 0 = default 8000 us (125 Hz).
#ifndef FRAME_US
#define FRAME_US 0
#endif

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_BNO055.h>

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
static void probeAdc(Adc& a) {
  Wire.beginTransmission(a.addr);
  a.probeErr = Wire.endTransmission();
  a.present = (a.probeErr == 0);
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

static const char* chipName(const Adc& a) { return a.present ? (a.addr == 0x48 ? "ADS1015" : "ADS1115") : "NONE"; }

static bool initBno(uint8_t addr) {
  bno = Adafruit_BNO055(55, addr, &Wire);
  if (!bno.begin()) return false;
  delay(20);
  bno.setExtCrystalUse(true);
  bnoAddr = addr;
  return true;
}

static void printInfo() {
  Serial.printf("INFO,fw=4,adcA=0x%02X:%s,adcB=0x%02X:%s,bno=%d,bnoAddr=0x%02X,rateHz=%lu,fsV=2.048,fsVB=4.096\n",
                adcA.addr, chipName(adcA), adcB.addr, chipName(adcB),
                bnoReady ? 1 : 0, bnoAddr, static_cast<unsigned long>(1000000 / kFramePeriodUs));
  const Adc* adcs[2] = {&adcA, &adcB};
  for (const Adc* a : adcs) {
    Serial.printf("CHIP,0x%02X,%s,conv_us=%lu,err=%u\n", a->addr, chipName(*a),
                  static_cast<unsigned long>(a->probeConvUs), a->probeErr);
  }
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
  Serial.begin(115200);
  const uint32_t t0 = millis();
  while (!Serial && millis() - t0 < 2000) delay(10);

  Wire.begin(kSdaPin, kSclPin);
  Wire.setClock(100000);
  Wire.setTimeOut(50);

  probeAdc(adcA);
  probeAdc(adcB);
  bnoReady = initBno(0x28) || initBno(0x29);
  // Stream at 400 kHz: 100 kHz is far too slow for 125 Hz frames.
  Wire.setClock(400000);

  // B0 continuous at 860 SPS (MODE bit cleared), +/-4.096 V.
  if (adcB.present) writeReg(adcB.addr, 0x01, configWord(adcB, 0, kStreamDr) & ~(1u << 8));

  printInfo();
  nextFrameUs = micros();
}

void loop() {
  while (Serial.available() > 0) {
    const char cmd = static_cast<char>(Serial.read());
    if (cmd == 'i' || cmd == 'I') printInfo();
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

  Serial.printf("D,%lu,%lu,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%ld,%.3f,%.3f,%.3f,%.4f,%.4f,%.4f,%.4f,%u%u%u%u,%u,%lu\n",
                static_cast<unsigned long>(seq++), static_cast<unsigned long>(frameStart),
                static_cast<long>(uvA[0]), static_cast<long>(uvA[1]), static_cast<long>(uvA[2]), static_cast<long>(uvA[3]),
                static_cast<long>(uvB[0]), static_cast<long>(uvB[1]), static_cast<long>(uvB[2]), static_cast<long>(uvB[3]),
                ax, ay, az, qw, qx, qy, qz, calSys, calGyro, calAccel, calMag,
                static_cast<unsigned>(flags), static_cast<unsigned long>(busyUs));
}
