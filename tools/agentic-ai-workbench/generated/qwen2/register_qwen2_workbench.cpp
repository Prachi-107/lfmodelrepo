// SPDX-License-Identifier: Apache-2.0
/**
 * @file   register_qwen2_workbench.cpp
 * @brief  Registers the generated Qwen2 model (Agentic AI Workbench).
 * @note   Call causallm::registerQwen2Workbench() after the built-in registrations;
 *         it replaces any earlier registration under the same architecture name.
 */
#include <factory.h>

#include "qwen2_workbench_causallm.h"

namespace causallm {

void registerQwen2Workbench() {
  Factory::Instance().registerModel(
    "Qwen2ForCausalLM", [](json cfg, json generation_cfg, json nntr_cfg) {
      return std::make_unique<Qwen2WorkbenchCausalLM>(cfg, generation_cfg, nntr_cfg);
    });
}

} // namespace causallm
