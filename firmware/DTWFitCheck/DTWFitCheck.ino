#include <Arduino.h>
#include <math.h>
#include <esp_ota_ops.h>
#include <esp_partition.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include "dtw.h"

#if !defined(CONFIG_IDF_TARGET_ESP32S3)
#error "Select ESP32S3 Dev Module."
#endif
#if defined(BOARD_HAS_PSRAM)
#error "This fit check requires Tools > PSRAM > Disabled."
#endif

SET_LOOP_TASK_STACK_SIZE(8192);

// Static storage, NOT the Arduino task's small stack. All five buffers and the
// DTW rows are exercised by the dummy pipeline and visible in the linker map.
static dtw::Workspace workspace;

// A tiny hand-written fixture in application flash, not an ASL sign dataset.
static const dtw::Frame keyframes[] = {
    {{0, 0, 0}, {0.2f, 0.3f, 0.4f, 0.5f, 0.6f}, {1, 0, 0, 0}},
    {{2, -1, 0.5f}, {0.3f, 0.6f, 0.7f, 0.5f, 0.6f}, {0.98f, 0, 0, 0.2f}},
    {{-2, 1, -0.5f}, {0.2f, 0.3f, 0.4f, 0.5f, 0.6f}, {1, 0, 0, 0}},
    {{2, -1, 0.5f}, {0.3f, 0.6f, 0.7f, 0.5f, 0.6f}, {0.98f, 0, 0, 0.2f}},
    {{0, 0, 0}, {0.2f, 0.3f, 0.4f, 0.5f, 0.6f}, {1, 0, 0, 0}},
};

static void fillDummyInput(dtw::Frame* output) {
  for (size_t i = 0; i < dtw::kMaxInputFrames; ++i) {
    const float t = 4.0f * i / (dtw::kMaxInputFrames - 1);
    const size_t left = static_cast<size_t>(t);
    const size_t right = left < 4 ? left + 1 : 4;
    const float fraction = t - left;
    const dtw::Frame& a = keyframes[left];
    const dtw::Frame& b = keyframes[right];
    for (size_t c = 0; c < 3; ++c) output[i].acceleration[c] = a.acceleration[c] + fraction * (b.acceleration[c] - a.acceleration[c]);
    for (size_t c = 0; c < 5; ++c) output[i].flex[c] = a.flex[c] + fraction * (b.flex[c] - a.flex[c]);
    for (size_t c = 0; c < 4; ++c) output[i].quaternion[c] = a.quaternion[c] + fraction * (b.quaternion[c] - a.quaternion[c]);
  }
}

static bool readDummyTemplate(void* context, size_t index, uint16_t& word,
                              dtw::PackedFrame* destination) {
  if (index != 0) return false;
  dtw::Workspace& ws = *static_cast<dtw::Workspace*>(context);
  fillDummyInput(ws.incoming);
  if (dtw::prepare(ws.incoming, dtw::kMaxInputFrames, ws.candidate) != dtw::Status::Ok) return false;
  word = 7;
  return dtw::pack(ws.candidate, destination) == dtw::Status::Ok;
}

static void printMemory(const char* label) {
  Serial.printf("%s: internal free heap=%lu B; minimum=%lu B; largest block=%lu B\n",
                label, static_cast<unsigned long>(ESP.getFreeHeap()),
                static_cast<unsigned long>(ESP.getMinFreeHeap()),
                static_cast<unsigned long>(ESP.getMaxAllocHeap()));
  // ESP-IDF reports this in bytes (unlike upstream FreeRTOS ports).
  Serial.printf("Arduino task unused-stack minimum: %lu B (8192 B allocated)\n",
                static_cast<unsigned long>(uxTaskGetStackHighWaterMark(nullptr)));
}

void setup() {
  Serial.begin(115200);
  const uint32_t started = millis();
  while (!Serial && millis() - started < 3000) delay(10);
  Serial.println("\nDTW memory-fit smoke check -- dummy data only");
  Serial.printf("Chip: %s; Arduino core: %s\n", ESP.getChipModel(), ESP.getCoreVersion());
  Serial.printf("Flash chip: %lu B; firmware-available PSRAM: %lu B\n",
                static_cast<unsigned long>(ESP.getFlashChipSize()),
                static_cast<unsigned long>(ESP.getPsramSize()));
  Serial.println("PSRAM is disabled; zero does not prove physical absence.");
  Serial.printf("Recognizer workspace: %u B; budget: 32768 B\n", static_cast<unsigned>(sizeof(workspace)));
  printMemory("Before matching");

  const esp_partition_t* app = esp_ota_get_running_partition();
  const esp_partition_t* bank = esp_partition_find_first(
      ESP_PARTITION_TYPE_DATA, static_cast<esp_partition_subtype_t>(0x40), "templates");
  if (app) Serial.printf("Running app: offset=0x%lx capacity=%lu B\n",
                        static_cast<unsigned long>(app->address), static_cast<unsigned long>(app->size));
  if (bank) Serial.printf("Templates: offset=0x%lx capacity=%lu B\n",
                         static_cast<unsigned long>(bank->address), static_cast<unsigned long>(bank->size));
  const bool layoutOk = app && bank && app->address == 0x10000 && app->size == 0x180000 &&
                        bank->address == 0x190000 && bank->size == 0x200000 &&
                        ESP.getFlashChipSize() >= 4 * 1024 * 1024 && ESP.getPsramSize() == 0;
  const size_t required = dtw::bankBytes(dtw::kMaxTemplates);
  const bool capacityOk = bank && required <= bank->size;
  Serial.printf("Capacity for 200 words x 3 templates: %u B required -- %s\n",
                static_cast<unsigned>(required), capacityOk ? "FITS" : "FAIL");
  Serial.println("Template partition is reserved only. No sign library is written or erased.");

  fillDummyInput(workspace.incoming);
  dtw::Status status = dtw::prepare(workspace.incoming, dtw::kMaxInputFrames, workspace.query);
  dtw::Result result;
  if (status == dtw::Status::Ok) status = dtw::recognize(workspace, 1, readDummyTemplate, &workspace, result);
  const bool matchOk = status == dtw::Status::Ok && result.best.word == 7 &&
                       isfinite(result.best.score) && result.best.score < 0.0001f;
  Serial.printf("Dummy self-match: %s; status=%s; word=%u; score=%.8f\n",
                matchOk ? "PASS" : "FAIL", dtw::statusName(status), result.best.word, result.best.score);
  const float originalScore = result.best.score;
  for (auto& frame : workspace.query) for (float& q : frame.quaternion) q = -q;
  const dtw::Status signStatus = dtw::recognize(workspace, 1, readDummyTemplate, &workspace, result);
  const bool signOk = matchOk && signStatus == dtw::Status::Ok && result.best.word == 7 &&
                      fabsf(result.best.score - originalScore) < 0.00001f;
  const bool boundsOk = dtw::prepare(workspace.incoming, 0, workspace.query) == dtw::Status::InvalidLength;
  Serial.printf("Quaternion sign equivalence: %s; empty-input guard: %s\n",
                signOk ? "PASS" : "FAIL", boundsOk ? "PASS" : "FAIL");
  printMemory("After matching");
  Serial.printf("SMOKE CHECK: %s\n", layoutOk && capacityOk && matchOk && signOk && boundsOk ? "PASS" : "FAIL");
  Serial.println("This checks one dummy execution and storage capacity, not ASL accuracy or 600-template latency.");
  Serial.println("Finished. Reset with Serial Monitor open to repeat.");
}

void loop() { delay(100); }
