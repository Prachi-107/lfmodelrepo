// SPDX-License-Identifier: Apache-2.0
/**
 * @file   register_lfm2_workbench.cpp
 * @brief  Registers the generated Lfm2 model (Agentic AI Workbench).
 * @note   Call causallm::registerLfm2Workbench() after the built-in registrations;
 *         it replaces any earlier registration under the same architecture name.
 */
#include <factory.h>

#include "lfm2_causallm_workbench.h"

namespace causallm {

void registerLfm2Workbench() {
  Factory::Instance().registerModel(
    "Lfm2ForCausalLM", [](json cfg, json generation_cfg, json nntr_cfg) {
      return std::make_unique<Lfm2WorkbenchCausalLM>(cfg, generation_cfg, nntr_cfg);
    });
}

} // namespace causallm
