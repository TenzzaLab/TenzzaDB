// SPDX-License-Identifier: Apache-2.0
// Thin include facade for unified O(|dict|) LocalDict / GlobalDict pushdown and
// fused zero-intermediate GPU string chain evaluators.
// Include order is mandatory: string_dict_transforms.hpp defines DictPushdownDev/Host
// required by string_dict_preds.hpp and its fused predicate/dict kernel includes.
#pragma once

#include "string/string_dict_transforms.hpp"
#include "string/string_dict_preds.hpp"
