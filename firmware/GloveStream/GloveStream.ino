// GloveStream v3 — raw sensor stream for diagnostics and recording.
//
// v3 changes (vs v2):
//   * ADC range +/-2.048 V (was +/-4.096 V): twice the counts per mV (flex nodes stay below ~1.5 V).
//   * Chip type is decided by the low 4 bits of real conversions (always 0 on a 12-bit ADS1015,
//     almost never on a 16-bit ADS1115) and only then by conversion time. Override with ADC_A_TYPE / ADC_B_TYPE.
//   * Conversion wait and frame period follow the chip (ADS1115: 125 Hz, ADS1015: 250 Hz): an ADS1115 needs ~1.2 ms per channel at 860 SPS,
//     an ADS1015 ~0.3 ms at 3300 SPS. v2 waited 0.38 ms for both, which on an ADS1115 reads an
//     unfinished conversion (previous / mixed channel).
//   * Both chips are read as 16-bit (an ADS1015 result is left-justified, so the same scale applies).
//   * flags bit5 = an ADC input hit full scale.
//
// The firmware does no filtering or normalization: it reads ALL 8 ADC inputs
// (AIN0..3 on 0x48, AIN0 on 0x49) as raw single-ended voltages and streams them at a
// fixed high rate (see kFramePeriodUs). Finger mapping, filtering and calibration live in Python, so a
// wrong mapping or a dead channel shows up in the data instead of being hidden.
//
// At boot each ADC is identified by MEASUREMENT, not by its board label:
//   1) Conversion time at the slowest data-rate code (DR=000):
//        ADS1015 -> 128 SPS (~7.8 ms)    ADS1115 -> 8 SPS (~125 ms)
//   2) Low 4 bits of the conversion register: always 0 on a 12-bit ADS1015.
//
// Serial lines (115200 baud):
//   INFO,fw=3,adcA=0x48:<type>,adcB=0x49:<type>,bno=<0|1>,bnoAddr=0x..,rateHz=<n>,fsV=2.048
//   CHIP,<0xAddr>,<type>,conv_us=<us>,lsb_nonzero=<k>/<n>
//   D,seq,t_ms,a0,a1,a2,a3,b0,b1,b2,b3,ax,ay,az,qw,qx,qy,qz,SGAM,flags,busy_us
//     a* = 0x48 AIN0..3, b* = 0x49 AIN0..3, integer microvolts, range +/-2.048 V (-999999 = read failed
//     or not read: only B0 is read on 0x49, B1..B3 are always -999999)
//     IMU: quaternion and linear accel each refresh at 50 Hz, repeated in between.
//     flags: bit0 adcA missing, bit1 adcB missing, bit2 BNO missing,
//            bit3 frame started late (> half a period), bit4 an ADC read failed, bit5 ADC at full scale
// Commands: 'i' -> reprint INFO + CHIP lines.

// Frame period: 0 = automatic (ADS1015 on 0x48 -> 4000 us / 250 Hz, ADS1115 -> 8000 us / 125 Hz).
#ifndef FRAME_US
#define FRAME_US 0
#endif
// Chip type: 0 = measure at boot, 1 = ADS1015, 2 = ADS1115.
// The glove board has TWO ADS1115 (schematic ADC1 @0x48, ADC2 @0x49), so both are fixed to ADS1115.
// The boot measurement still runs and is printed on the CHIP lines as a cross-check.
#ifndef ADC_A_TYPE
#define ADC_A_TYPE 2
#endif
#ifndef ADC_B_TYPE
#define ADC_B_TYPE 2
#endif

#include <Arduino.h>
#include <Wire.h>
#include <Adafruit_BNO055.h>

constexpr int kSdaPin = 7;
constexpr int kSclPin = 6;
uint32_t kFramePeriodUs = 4000;                // set in setup() from FRAME_US / chip type
// Fixed conversion waits instead of polling (polling costs an I2C read each time).
// Measured from the END of the config write, with ~25% margin for the chips' +/-10% clock.
uint32_t kConvWaitAUs = 380;              // ADS1015 @ 3300 SPS: 303 us nominal; ADS1115 @ 860 SPS: 1163 us -> 1350
// 0x49 (ADS1115) runs in CONTINUOUS mode on B0 at its maximum 860 SPS: it converts
// nonstop on its own, and each frame simply reads the newest result (no waiting).
constexpr uint32_t kImuPeriodUs = 10000;  // BNO055 fusion output is 100 Hz
constexpr int32_t kReadFailUv = -999999;

enum ChipType : uint8_t { CHIP_NONE = 0, CHIP_ADS1015, CHIP_ADS1115 };

struct Adc {
  uint8_t addr;
  ChipType type;
  uint32_t probeConvUs;
  uint8_t lsbNonzero;
  uint8_t lsbTotal;
  uint8_t probeErr;  // 0 ok, 1..5 Wire error on address ACK, 100 config write failed, 101 no conversion
};

Adc adcA = {0x48, CHIP_NONE, 0, 0, 0, 0};
Adc adcB = {0x49, CHIP_NONE, 0, 0, 0, 0};

Adafruit_BNO055 bno(55, 0x28, &Wire);
bool bnoReady = false;
uint8_t bnoAddr = 0;

uint32_t seq = 0;
uint32_t nextFrameUs = 0;

// ---------------------------------------------------------------------------
// Minimal ADS1x15 register access (works for both chips)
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

// Config: start single-shot, AINch vs GND, PGA +/-2.048 V, single-shot mode, comparator off.
static uint16_t configWord(uint8_t ch, uint8_t dr) {
  return 0x8000 | (static_cast<uint16_t>(4 + ch) << 12) | (2u << 9) | (1u << 8) |
         (static_cast<uint16_t>(dr & 0x7) << 5) | 0x0003;
}

// Data-rate code used while streaming.
static uint8_t streamDr(const Adc& a) {
  return a.type == CHIP_ADS1015 ? 0x6   // ADS1015: 3300 SPS (~0.3 ms)
                                : 0x7;  // ADS1115: 860 SPS (~1.2 ms)
}

static bool startConv(const Adc& a, uint8_t ch, uint8_t dr) {
  return writeReg(a.addr, 0x01, configWord(ch, dr));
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
  (void)a;
  const int16_t s = static_cast<int16_t>(reg);           // ADS1015 is left-justified: same 16-bit scale
  if (s >= 32752 || s <= -32768) g_saturated = true;      // within one ADS1015 step of full scale
  return static_cast<int32_t>(s) * 125 / 2;               // 62.5 uV / count at +/-2.048 V
}

// ---------------------------------------------------------------------------
// Chip identification by measurement
// ---------------------------------------------------------------------------
static void probeAdc(Adc& a) {
  a.type = CHIP_NONE;
  Wire.beginTransmission(a.addr);
  a.probeErr = Wire.endTransmission();
  if (a.probeErr != 0) return;  // nothing ACKs at this address

  // The chip keeps its settings across an ESP32 reset. If an earlier run left it in
  // continuous mode, stop it first (single-shot, no start) and let any conversion finish,
  // otherwise the timing test below measures the leftover fast conversion.
  writeReg(a.addr, 0x01, configWord(0, 0x0) & ~0x8000);
  delay(150);

  // Test 1: conversion time at the slowest data-rate code.
  uint32_t t0 = micros();
  if (!startConv(a, 0, 0x0)) { a.probeErr = 100; return; }
  if (!waitConv(a, 400000)) { a.probeErr = 101; return; }
  a.probeConvUs = micros() - t0;

  // Test 2: low nibble of the conversion register across all 4 inputs.
  a.lsbNonzero = 0;
  a.lsbTotal = 0;
  for (uint8_t rep = 0; rep < 4; ++rep) {
    for (uint8_t ch = 0; ch < 4; ++ch) {
      uint16_t reg = 0;
      if (startConv(a, ch, 0x4) && waitConv(a, 20000) && readReg(a.addr, 0x00, reg)) {
        ++a.lsbTotal;
        if (reg & 0x000F) ++a.lsbNonzero;
      }
    }
  }
  // The low nibble decides when we have enough samples (ADS1015: always 0; ADS1115: ~15/16 non-zero).
  // Otherwise timing (40 ms sits between 7.8 ms and 125 ms by a wide margin).
  if (a.lsbTotal >= 8) a.type = (a.lsbNonzero > 0) ? CHIP_ADS1115 : CHIP_ADS1015;
  else a.type = (a.probeConvUs > 40000) ? CHIP_ADS1115 : CHIP_ADS1015;
}

static const char* chipName(ChipType t) {
  switch (t) {
    case CHIP_ADS1015: return "ADS1015";
    case CHIP_ADS1115: return "ADS1115";
    default: return "NONE";
  }
}

static bool initBno(uint8_t addr) {
  bno = Adafruit_BNO055(55, addr, &Wire);
  if (!bno.begin()) return false;
  delay(20);
  bno.setExtCrystalUse(true);
  bnoAddr = addr;
  return true;
}

static void printInfo() {
  Serial.printf("INFO,fw=3,adcA=0x%02X:%s,adcB=0x%02X:%s,bno=%d,bnoAddr=0x%02X,rateHz=%lu,fsV=2.048\n",
                adcA.addr, chipName(adcA.type), adcB.addr, chipName(adcB.type),
                bnoReady ? 1 : 0, bnoAddr, static_cast<unsigned long>(1000000 / kFramePeriodUs));
  const Adc* adcs[2] = {&adcA, &adcB};
  for (const Adc* a : adcs) {
    Serial.printf("CHIP,0x%02X,%s,conv_us=%lu,lsb_nonzero=%u/%u,err=%u\n", a->addr, chipName(a->type),
                  static_cast<unsigned long>(a->probeConvUs), a->lsbNonzero, a->lsbTotal, a->probeErr);
  }
}

static bool readConv(const Adc& a, int32_t& uv) {
  uint16_t reg = 0;
  if (!readReg(a.addr, 0x00, reg)) return false;
  uv = regToUv(a, reg);
  return true;
}

// Reads A0..A3 (0x48) one after another (single-shot, 3300 SPS), then B0's newest sample.
static bool readAllInputs(int32_t uvA[4], int32_t uvB[4]) {
  bool ok = true;
  for (uint8_t ch = 0; ch < 4; ++ch) uvA[ch] = uvB[ch] = kReadFailUv;

  if (adcA.type != CHIP_NONE) {
    for (uint8_t ch = 0; ch < 4; ++ch) {
      if (!startConv(adcA, ch, streamDr(adcA))) { ok = false; continue; }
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
  if (adcB.type != CHIP_NONE && !readConv(adcB, uvB[0])) ok = false;   // newest continuous sample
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
  // Stream at 400 kHz: 100 kHz is far too slow for 160 Hz frames.
  Wire.setClock(400000);

#if ADC_A_TYPE == 1
  adcA.type = CHIP_ADS1015;
#elif ADC_A_TYPE == 2
  adcA.type = CHIP_ADS1115;
#endif
#if ADC_B_TYPE == 1
  adcB.type = CHIP_ADS1015;
#elif ADC_B_TYPE == 2
  adcB.type = CHIP_ADS1115;
#endif
  // B0 continuous (re-written in case the override changed the type: DR 0x7 = 860 / 3300 SPS)
  if (adcB.type != CHIP_NONE) writeReg(adcB.addr, 0x01, configWord(0, 0x7) & ~(1u << 8));
  kConvWaitAUs = (adcA.type == CHIP_ADS1115) ? 1350 : 380;
  kFramePeriodUs = FRAME_US ? FRAME_US : ((adcA.type == CHIP_ADS1115) ? 8000 : 4000);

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
  if (adcA.type == CHIP_NONE) flags |= (1u << 0);
  if (adcB.type == CHIP_NONE) flags |= (1u << 1);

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
