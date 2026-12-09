// SPDX-License-Identifier: Apache-2.0
/**
 * @file   register_bert_for_masked_lm_workbench.cpp
 * @brief  Registers the generated BertForMaskedLM model (Agentic AI Workbench).
 * @note   Call causallm::registerBertForMaskedLMWorkbench() after the built-in registrations;
 *         it replaces any earlier registration under the same architecture name.
 */
#include <factory.h>

#include "bert_for_masked_lm_workbench_causallm.h"

namespace causallm {

void registerBertForMaskedLMWorkbench() {
  Factory::Instance().registerModel(
    "BertForMaskedLM", [](json cfg, json generation_cfg, json nntr_cfg) {
      return std::make_unique<BertForMaskedLMWorkbenchCausalLM>(cfg, generation_cfg, nntr_cfg);
    });
}

} // namespace causallm
