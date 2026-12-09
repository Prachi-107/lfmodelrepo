// SPDX-License-Identifier: Apache-2.0
/**
 * @file   register_qwen3_workbench.cpp
 * @brief  Registers the generated Qwen3 model (Agentic AI Workbench).
 * @note   Call causallm::registerQwen3Workbench() after the built-in registrations;
 *         it replaces any earlier registration under the same architecture name.
 */
#include <factory.h>

#include "qwen3_workbench_causallm.h"

namespace causallm {

void registerQwen3Workbench() {
  Factory::Instance().registerModel(
    "Qwen3ForCausalLM", [](json cfg, json generation_cfg, json nntr_cfg) {
      return std::make_unique<Qwen3WorkbenchCausalLM>(cfg, generation_cfg, nntr_cfg);
    });
}

} // namespace causallm
