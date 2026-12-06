#pragma once
#include "stub_state.h"
typedef void *TaskHandle_t;
typedef int BaseType_t;
#define pdPASS 1
#define pdFAIL 0
inline BaseType_t xTaskCreatePinnedToCore(void (*)(void *), const char *, unsigned stack, void *, int prio,
                                          TaskHandle_t *handle, int core) {
  stub.task_stack = stack; stub.task_priority = prio; stub.task_core = core;
  if (stub.task_create_fails) return pdFAIL;
  static int token;
  if (handle) *handle = &token;
  return pdPASS;
}
