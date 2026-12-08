// SPDX-License-Identifier: Apache-2.0
/**
 * @file   register_olmo2_workbench.cpp
 * @brief  Registers the generated Olmo2 model (Agentic AI Workbench).
 * @note   Call causallm::registerOlmo2Workbench() after the built-in registrations;
 *         it replaces any earlier registration under the same architecture name.
 */
#include <factory.h>

#include "olmo2_workbench_causallm.h"

namespace causallm {

void registerOlmo2Workbench() {
  Factory::Instance().registerModel(
    "Olmo2ForCausalLM", [](json cfg, json generation_cfg, json nntr_cfg) {
      return std::make_unique<Olmo2WorkbenchCausalLM>(cfg, generation_cfg, nntr_cfg);
    });
}

} // namespace causallm
