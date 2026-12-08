/*
 * v4.cuh - V4 = V3 stages, but the data stays on the GPU between stages (one idea:
 *          remove the round-trip copies), with pinned host memory for the copies left.
 * Authors: DHDH
 * External sources: none
 */
#pragma once

#include "v3/v3.cuh"
