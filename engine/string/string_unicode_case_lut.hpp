// SPDX-License-Identifier: Apache-2.0
// Full-Unicode (all 1,114,112 codepoints U+0000..U+10FFFF) DuckDB 1.3.0 (utf8proc)
// Case-Folding GPU LUT & UTF-8 Trim/Left/Right Helpers.
// Portable NVIDIA CUDA + AMD ROCm HIP (wave32/wave64 safe).
//
// Case-folding coverage (100% DuckDB 1.3.0 parity, verified 0 mismatches / 1,114,112 cps):
//   - ASCII (U+0000..U+007F): branchless SWAR 8-byte fast path (zero LUT access)
//   - All non-ASCII Unicode (BMP + Supplementary planes U+0080..U+10FFFF):
//     exact 1-codepoint-to-1-codepoint utf8proc mapping, including variable-UTF-8-byte-length
//     mappings (e.g. 'ß' 2B -> 'ẞ' 3B, 'İ' 2B -> 'i' 1B, 'ı' 2B -> 'I' 1B, 'ſ' 2B -> 'S' 1B)
//     and all uncased scripts/symbols/emoji/BOM.
//   - Malformed/overlong/surrogate UTF-8 byte sequences fail closed cleanly.

#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define TENZZA_UTF8_HD __host__ __device__ __forceinline__
#else
#define TENZZA_UTF8_HD inline
#endif

namespace tenzza::string::utf8_case {

constexpr uint32_t kMaxTrimMultiByteCps = 64u;

struct UnicodeCaseRun {
    uint32_t start;          // Inclusive start codepoint (>= 0x80)
    uint32_t end_and_step2;  // Bits [0..30]: inclusive end cp; Bit 31: 1 => stride 2, 0 => stride 1
    int32_t delta;           // Signed offset added to matching codepoint
};

constexpr int32_t kNumUnicodeLowerRuns = 181;
constexpr int32_t kNumUnicodeUpperRuns = 200;

static constexpr UnicodeCaseRun kUnicodeLowerHost[kNumUnicodeLowerRuns] = {
    {0x0000C0u, 0x000000D6u, 32}, {0x0000D8u, 0x000000DEu, 32}, {0x000100u, 0x8000012Eu, 1},
    {0x000130u, 0x00000130u, -199}, {0x000132u, 0x80000136u, 1}, {0x000139u, 0x80000147u, 1},
    {0x00014Au, 0x80000176u, 1}, {0x000178u, 0x00000178u, -121}, {0x000179u, 0x8000017Du, 1},
    {0x000181u, 0x00000181u, 210}, {0x000182u, 0x80000184u, 1}, {0x000186u, 0x00000186u, 206},
    {0x000187u, 0x00000187u, 1}, {0x000189u, 0x0000018Au, 205}, {0x00018Bu, 0x0000018Bu, 1},
    {0x00018Eu, 0x0000018Eu, 79}, {0x00018Fu, 0x0000018Fu, 202}, {0x000190u, 0x00000190u, 203},
    {0x000191u, 0x00000191u, 1}, {0x000193u, 0x00000193u, 205}, {0x000194u, 0x00000194u, 207},
    {0x000196u, 0x00000196u, 211}, {0x000197u, 0x00000197u, 209}, {0x000198u, 0x00000198u, 1},
    {0x00019Cu, 0x0000019Cu, 211}, {0x00019Du, 0x0000019Du, 213}, {0x00019Fu, 0x0000019Fu, 214},
    {0x0001A0u, 0x800001A4u, 1}, {0x0001A6u, 0x000001A6u, 218}, {0x0001A7u, 0x000001A7u, 1},
    {0x0001A9u, 0x000001A9u, 218}, {0x0001ACu, 0x000001ACu, 1}, {0x0001AEu, 0x000001AEu, 218},
    {0x0001AFu, 0x000001AFu, 1}, {0x0001B1u, 0x000001B2u, 217}, {0x0001B3u, 0x800001B5u, 1},
    {0x0001B7u, 0x000001B7u, 219}, {0x0001B8u, 0x000001B8u, 1}, {0x0001BCu, 0x000001BCu, 1},
    {0x0001C4u, 0x000001C4u, 2}, {0x0001C5u, 0x000001C5u, 1}, {0x0001C7u, 0x000001C7u, 2},
    {0x0001C8u, 0x000001C8u, 1}, {0x0001CAu, 0x000001CAu, 2}, {0x0001CBu, 0x800001DBu, 1},
    {0x0001DEu, 0x800001EEu, 1}, {0x0001F1u, 0x000001F1u, 2}, {0x0001F2u, 0x800001F4u, 1},
    {0x0001F6u, 0x000001F6u, -97}, {0x0001F7u, 0x000001F7u, -56}, {0x0001F8u, 0x8000021Eu, 1},
    {0x000220u, 0x00000220u, -130}, {0x000222u, 0x80000232u, 1}, {0x00023Au, 0x0000023Au, 10795},
    {0x00023Bu, 0x0000023Bu, 1}, {0x00023Du, 0x0000023Du, -163}, {0x00023Eu, 0x0000023Eu, 10792},
    {0x000241u, 0x00000241u, 1}, {0x000243u, 0x00000243u, -195}, {0x000244u, 0x00000244u, 69},
    {0x000245u, 0x00000245u, 71}, {0x000246u, 0x8000024Eu, 1}, {0x000370u, 0x80000372u, 1},
    {0x000376u, 0x00000376u, 1}, {0x00037Fu, 0x0000037Fu, 116}, {0x000386u, 0x00000386u, 38},
    {0x000388u, 0x0000038Au, 37}, {0x00038Cu, 0x0000038Cu, 64}, {0x00038Eu, 0x0000038Fu, 63},
    {0x000391u, 0x000003A1u, 32}, {0x0003A3u, 0x000003ABu, 32}, {0x0003CFu, 0x000003CFu, 8},
    {0x0003D8u, 0x800003EEu, 1}, {0x0003F4u, 0x000003F4u, -60}, {0x0003F7u, 0x000003F7u, 1},
    {0x0003F9u, 0x000003F9u, -7}, {0x0003FAu, 0x000003FAu, 1}, {0x0003FDu, 0x000003FFu, -130},
    {0x000400u, 0x0000040Fu, 80}, {0x000410u, 0x0000042Fu, 32}, {0x000460u, 0x80000480u, 1},
    {0x00048Au, 0x800004BEu, 1}, {0x0004C0u, 0x000004C0u, 15}, {0x0004C1u, 0x800004CDu, 1},
    {0x0004D0u, 0x8000052Eu, 1}, {0x000531u, 0x00000556u, 48}, {0x0010A0u, 0x000010C5u, 7264},
    {0x0010C7u, 0x000010C7u, 7264}, {0x0010CDu, 0x000010CDu, 7264}, {0x0013A0u, 0x000013EFu, 38864},
    {0x0013F0u, 0x000013F5u, 8}, {0x001C90u, 0x00001CBAu, -3008}, {0x001CBDu, 0x00001CBFu, -3008},
    {0x001E00u, 0x80001E94u, 1}, {0x001E9Eu, 0x00001E9Eu, -7615}, {0x001EA0u, 0x80001EFEu, 1},
    {0x001F08u, 0x00001F0Fu, -8}, {0x001F18u, 0x00001F1Du, -8}, {0x001F28u, 0x00001F2Fu, -8},
    {0x001F38u, 0x00001F3Fu, -8}, {0x001F48u, 0x00001F4Du, -8}, {0x001F59u, 0x80001F5Fu, -8},
    {0x001F68u, 0x00001F6Fu, -8}, {0x001F88u, 0x00001F8Fu, -8}, {0x001F98u, 0x00001F9Fu, -8},
    {0x001FA8u, 0x00001FAFu, -8}, {0x001FB8u, 0x00001FB9u, -8}, {0x001FBAu, 0x00001FBBu, -74},
    {0x001FBCu, 0x00001FBCu, -9}, {0x001FC8u, 0x00001FCBu, -86}, {0x001FCCu, 0x00001FCCu, -9},
    {0x001FD8u, 0x00001FD9u, -8}, {0x001FDAu, 0x00001FDBu, -100}, {0x001FE8u, 0x00001FE9u, -8},
    {0x001FEAu, 0x00001FEBu, -112}, {0x001FECu, 0x00001FECu, -7}, {0x001FF8u, 0x00001FF9u, -128},
    {0x001FFAu, 0x00001FFBu, -126}, {0x001FFCu, 0x00001FFCu, -9}, {0x002126u, 0x00002126u, -7517},
    {0x00212Au, 0x0000212Au, -8383}, {0x00212Bu, 0x0000212Bu, -8262}, {0x002132u, 0x00002132u, 28},
    {0x002160u, 0x0000216Fu, 16}, {0x002183u, 0x00002183u, 1}, {0x0024B6u, 0x000024CFu, 26},
    {0x002C00u, 0x00002C2Fu, 48}, {0x002C60u, 0x00002C60u, 1}, {0x002C62u, 0x00002C62u, -10743},
    {0x002C63u, 0x00002C63u, -3814}, {0x002C64u, 0x00002C64u, -10727}, {0x002C67u, 0x80002C6Bu, 1},
    {0x002C6Du, 0x00002C6Du, -10780}, {0x002C6Eu, 0x00002C6Eu, -10749}, {0x002C6Fu, 0x00002C6Fu, -10783},
    {0x002C70u, 0x00002C70u, -10782}, {0x002C72u, 0x00002C72u, 1}, {0x002C75u, 0x00002C75u, 1},
    {0x002C7Eu, 0x00002C7Fu, -10815}, {0x002C80u, 0x80002CE2u, 1}, {0x002CEBu, 0x80002CEDu, 1},
    {0x002CF2u, 0x00002CF2u, 1}, {0x00A640u, 0x8000A66Cu, 1}, {0x00A680u, 0x8000A69Au, 1},
    {0x00A722u, 0x8000A72Eu, 1}, {0x00A732u, 0x8000A76Eu, 1}, {0x00A779u, 0x8000A77Bu, 1},
    {0x00A77Du, 0x0000A77Du, -35332}, {0x00A77Eu, 0x8000A786u, 1}, {0x00A78Bu, 0x0000A78Bu, 1},
    {0x00A78Du, 0x0000A78Du, -42280}, {0x00A790u, 0x8000A792u, 1}, {0x00A796u, 0x8000A7A8u, 1},
    {0x00A7AAu, 0x0000A7AAu, -42308}, {0x00A7ABu, 0x0000A7ABu, -42319}, {0x00A7ACu, 0x0000A7ACu, -42315},
    {0x00A7ADu, 0x0000A7ADu, -42305}, {0x00A7AEu, 0x0000A7AEu, -42308}, {0x00A7B0u, 0x0000A7B0u, -42258},
    {0x00A7B1u, 0x0000A7B1u, -42282}, {0x00A7B2u, 0x0000A7B2u, -42261}, {0x00A7B3u, 0x0000A7B3u, 928},
    {0x00A7B4u, 0x8000A7C2u, 1}, {0x00A7C4u, 0x0000A7C4u, -48}, {0x00A7C5u, 0x0000A7C5u, -42307},
    {0x00A7C6u, 0x0000A7C6u, -35384}, {0x00A7C7u, 0x8000A7C9u, 1}, {0x00A7D0u, 0x0000A7D0u, 1},
    {0x00A7D6u, 0x8000A7D8u, 1}, {0x00A7F5u, 0x0000A7F5u, 1}, {0x00FF21u, 0x0000FF3Au, 32},
    {0x010400u, 0x00010427u, 40}, {0x0104B0u, 0x000104D3u, 40}, {0x010570u, 0x0001057Au, 39},
    {0x01057Cu, 0x0001058Au, 39}, {0x01058Cu, 0x00010592u, 39}, {0x010594u, 0x00010595u, 39},
    {0x010C80u, 0x00010CB2u, 64}, {0x0118A0u, 0x000118BFu, 32}, {0x016E40u, 0x00016E5Fu, 32},
    {0x01E900u, 0x0001E921u, 34},
};

static constexpr UnicodeCaseRun kUnicodeUpperHost[kNumUnicodeUpperRuns] = {
    {0x0000B5u, 0x000000B5u, 743}, {0x0000DFu, 0x000000DFu, 7615}, {0x0000E0u, 0x000000F6u, -32},
    {0x0000F8u, 0x000000FEu, -32}, {0x0000FFu, 0x000000FFu, 121}, {0x000101u, 0x8000012Fu, -1},
    {0x000131u, 0x00000131u, -232}, {0x000133u, 0x80000137u, -1}, {0x00013Au, 0x80000148u, -1},
    {0x00014Bu, 0x80000177u, -1}, {0x00017Au, 0x8000017Eu, -1}, {0x00017Fu, 0x0000017Fu, -300},
    {0x000180u, 0x00000180u, 195}, {0x000183u, 0x80000185u, -1}, {0x000188u, 0x00000188u, -1},
    {0x00018Cu, 0x0000018Cu, -1}, {0x000192u, 0x00000192u, -1}, {0x000195u, 0x00000195u, 97},
    {0x000199u, 0x00000199u, -1}, {0x00019Au, 0x0000019Au, 163}, {0x00019Eu, 0x0000019Eu, 130},
    {0x0001A1u, 0x800001A5u, -1}, {0x0001A8u, 0x000001A8u, -1}, {0x0001ADu, 0x000001ADu, -1},
    {0x0001B0u, 0x000001B0u, -1}, {0x0001B4u, 0x800001B6u, -1}, {0x0001B9u, 0x000001B9u, -1},
    {0x0001BDu, 0x000001BDu, -1}, {0x0001BFu, 0x000001BFu, 56}, {0x0001C5u, 0x000001C5u, -1},
    {0x0001C6u, 0x000001C6u, -2}, {0x0001C8u, 0x000001C8u, -1}, {0x0001C9u, 0x000001C9u, -2},
    {0x0001CBu, 0x000001CBu, -1}, {0x0001CCu, 0x000001CCu, -2}, {0x0001CEu, 0x800001DCu, -1},
    {0x0001DDu, 0x000001DDu, -79}, {0x0001DFu, 0x800001EFu, -1}, {0x0001F2u, 0x000001F2u, -1},
    {0x0001F3u, 0x000001F3u, -2}, {0x0001F5u, 0x000001F5u, -1}, {0x0001F9u, 0x8000021Fu, -1},
    {0x000223u, 0x80000233u, -1}, {0x00023Cu, 0x0000023Cu, -1}, {0x00023Fu, 0x00000240u, 10815},
    {0x000242u, 0x00000242u, -1}, {0x000247u, 0x8000024Fu, -1}, {0x000250u, 0x00000250u, 10783},
    {0x000251u, 0x00000251u, 10780}, {0x000252u, 0x00000252u, 10782}, {0x000253u, 0x00000253u, -210},
    {0x000254u, 0x00000254u, -206}, {0x000256u, 0x00000257u, -205}, {0x000259u, 0x00000259u, -202},
    {0x00025Bu, 0x0000025Bu, -203}, {0x00025Cu, 0x0000025Cu, 42319}, {0x000260u, 0x00000260u, -205},
    {0x000261u, 0x00000261u, 42315}, {0x000263u, 0x00000263u, -207}, {0x000265u, 0x00000265u, 42280},
    {0x000266u, 0x00000266u, 42308}, {0x000268u, 0x00000268u, -209}, {0x000269u, 0x00000269u, -211},
    {0x00026Au, 0x0000026Au, 42308}, {0x00026Bu, 0x0000026Bu, 10743}, {0x00026Cu, 0x0000026Cu, 42305},
    {0x00026Fu, 0x0000026Fu, -211}, {0x000271u, 0x00000271u, 10749}, {0x000272u, 0x00000272u, -213},
    {0x000275u, 0x00000275u, -214}, {0x00027Du, 0x0000027Du, 10727}, {0x000280u, 0x00000280u, -218},
    {0x000282u, 0x00000282u, 42307}, {0x000283u, 0x00000283u, -218}, {0x000287u, 0x00000287u, 42282},
    {0x000288u, 0x00000288u, -218}, {0x000289u, 0x00000289u, -69}, {0x00028Au, 0x0000028Bu, -217},
    {0x00028Cu, 0x0000028Cu, -71}, {0x000292u, 0x00000292u, -219}, {0x00029Du, 0x0000029Du, 42261},
    {0x00029Eu, 0x0000029Eu, 42258}, {0x000345u, 0x00000345u, 84}, {0x000371u, 0x80000373u, -1},
    {0x000377u, 0x00000377u, -1}, {0x00037Bu, 0x0000037Du, 130}, {0x0003ACu, 0x000003ACu, -38},
    {0x0003ADu, 0x000003AFu, -37}, {0x0003B1u, 0x000003C1u, -32}, {0x0003C2u, 0x000003C2u, -31},
    {0x0003C3u, 0x000003CBu, -32}, {0x0003CCu, 0x000003CCu, -64}, {0x0003CDu, 0x000003CEu, -63},
    {0x0003D0u, 0x000003D0u, -62}, {0x0003D1u, 0x000003D1u, -57}, {0x0003D5u, 0x000003D5u, -47},
    {0x0003D6u, 0x000003D6u, -54}, {0x0003D7u, 0x000003D7u, -8}, {0x0003D9u, 0x800003EFu, -1},
    {0x0003F0u, 0x000003F0u, -86}, {0x0003F1u, 0x000003F1u, -80}, {0x0003F2u, 0x000003F2u, 7},
    {0x0003F3u, 0x000003F3u, -116}, {0x0003F5u, 0x000003F5u, -96}, {0x0003F8u, 0x000003F8u, -1},
    {0x0003FBu, 0x000003FBu, -1}, {0x000430u, 0x0000044Fu, -32}, {0x000450u, 0x0000045Fu, -80},
    {0x000461u, 0x80000481u, -1}, {0x00048Bu, 0x800004BFu, -1}, {0x0004C2u, 0x800004CEu, -1},
    {0x0004CFu, 0x000004CFu, -15}, {0x0004D1u, 0x8000052Fu, -1}, {0x000561u, 0x00000586u, -48},
    {0x0010D0u, 0x000010FAu, 3008}, {0x0010FDu, 0x000010FFu, 3008}, {0x0013F8u, 0x000013FDu, -8},
    {0x001C80u, 0x00001C80u, -6254}, {0x001C81u, 0x00001C81u, -6253}, {0x001C82u, 0x00001C82u, -6244},
    {0x001C83u, 0x00001C84u, -6242}, {0x001C85u, 0x00001C85u, -6243}, {0x001C86u, 0x00001C86u, -6236},
    {0x001C87u, 0x00001C87u, -6181}, {0x001C88u, 0x00001C88u, 35266}, {0x001D79u, 0x00001D79u, 35332},
    {0x001D7Du, 0x00001D7Du, 3814}, {0x001D8Eu, 0x00001D8Eu, 35384}, {0x001E01u, 0x80001E95u, -1},
    {0x001E9Bu, 0x00001E9Bu, -59}, {0x001EA1u, 0x80001EFFu, -1}, {0x001F00u, 0x00001F07u, 8},
    {0x001F10u, 0x00001F15u, 8}, {0x001F20u, 0x00001F27u, 8}, {0x001F30u, 0x00001F37u, 8},
    {0x001F40u, 0x00001F45u, 8}, {0x001F51u, 0x80001F57u, 8}, {0x001F60u, 0x00001F67u, 8},
    {0x001F70u, 0x00001F71u, 74}, {0x001F72u, 0x00001F75u, 86}, {0x001F76u, 0x00001F77u, 100},
    {0x001F78u, 0x00001F79u, 128}, {0x001F7Au, 0x00001F7Bu, 112}, {0x001F7Cu, 0x00001F7Du, 126},
    {0x001F80u, 0x00001F87u, 8}, {0x001F90u, 0x00001F97u, 8}, {0x001FA0u, 0x00001FA7u, 8},
    {0x001FB0u, 0x00001FB1u, 8}, {0x001FB3u, 0x00001FB3u, 9}, {0x001FBEu, 0x00001FBEu, -7205},
    {0x001FC3u, 0x00001FC3u, 9}, {0x001FD0u, 0x00001FD1u, 8}, {0x001FE0u, 0x00001FE1u, 8},
    {0x001FE5u, 0x00001FE5u, 7}, {0x001FF3u, 0x00001FF3u, 9}, {0x00214Eu, 0x0000214Eu, -28},
    {0x002170u, 0x0000217Fu, -16}, {0x002184u, 0x00002184u, -1}, {0x0024D0u, 0x000024E9u, -26},
    {0x002C30u, 0x00002C5Fu, -48}, {0x002C61u, 0x00002C61u, -1}, {0x002C65u, 0x00002C65u, -10795},
    {0x002C66u, 0x00002C66u, -10792}, {0x002C68u, 0x80002C6Cu, -1}, {0x002C73u, 0x00002C73u, -1},
    {0x002C76u, 0x00002C76u, -1}, {0x002C81u, 0x80002CE3u, -1}, {0x002CECu, 0x80002CEEu, -1},
    {0x002CF3u, 0x00002CF3u, -1}, {0x002D00u, 0x00002D25u, -7264}, {0x002D27u, 0x00002D27u, -7264},
    {0x002D2Du, 0x00002D2Du, -7264}, {0x00A641u, 0x8000A66Du, -1}, {0x00A681u, 0x8000A69Bu, -1},
    {0x00A723u, 0x8000A72Fu, -1}, {0x00A733u, 0x8000A76Fu, -1}, {0x00A77Au, 0x8000A77Cu, -1},
    {0x00A77Fu, 0x8000A787u, -1}, {0x00A78Cu, 0x0000A78Cu, -1}, {0x00A791u, 0x8000A793u, -1},
    {0x00A794u, 0x0000A794u, 48}, {0x00A797u, 0x8000A7A9u, -1}, {0x00A7B5u, 0x8000A7C3u, -1},
    {0x00A7C8u, 0x8000A7CAu, -1}, {0x00A7D1u, 0x0000A7D1u, -1}, {0x00A7D7u, 0x8000A7D9u, -1},
    {0x00A7F6u, 0x0000A7F6u, -1}, {0x00AB53u, 0x0000AB53u, -928}, {0x00AB70u, 0x0000ABBFu, -38864},
    {0x00FF41u, 0x0000FF5Au, -32}, {0x010428u, 0x0001044Fu, -40}, {0x0104D8u, 0x000104FBu, -40},
    {0x010597u, 0x000105A1u, -39}, {0x0105A3u, 0x000105B1u, -39}, {0x0105B3u, 0x000105B9u, -39},
    {0x0105BBu, 0x000105BCu, -39}, {0x010CC0u, 0x00010CF2u, -64}, {0x0118C0u, 0x000118DFu, -32},
    {0x016E60u, 0x00016E7Fu, -32}, {0x01E922u, 0x0001E943u, -34},
};

#if defined(__CUDACC__) || defined(__HIPCC__)
__device__ __constant__ static const UnicodeCaseRun kUnicodeLowerDev[kNumUnicodeLowerRuns] = {
    {0x0000C0u, 0x000000D6u, 32}, {0x0000D8u, 0x000000DEu, 32}, {0x000100u, 0x8000012Eu, 1},
    {0x000130u, 0x00000130u, -199}, {0x000132u, 0x80000136u, 1}, {0x000139u, 0x80000147u, 1},
    {0x00014Au, 0x80000176u, 1}, {0x000178u, 0x00000178u, -121}, {0x000179u, 0x8000017Du, 1},
    {0x000181u, 0x00000181u, 210}, {0x000182u, 0x80000184u, 1}, {0x000186u, 0x00000186u, 206},
    {0x000187u, 0x00000187u, 1}, {0x000189u, 0x0000018Au, 205}, {0x00018Bu, 0x0000018Bu, 1},
    {0x00018Eu, 0x0000018Eu, 79}, {0x00018Fu, 0x0000018Fu, 202}, {0x000190u, 0x00000190u, 203},
    {0x000191u, 0x00000191u, 1}, {0x000193u, 0x00000193u, 205}, {0x000194u, 0x00000194u, 207},
    {0x000196u, 0x00000196u, 211}, {0x000197u, 0x00000197u, 209}, {0x000198u, 0x00000198u, 1},
    {0x00019Cu, 0x0000019Cu, 211}, {0x00019Du, 0x0000019Du, 213}, {0x00019Fu, 0x0000019Fu, 214},
    {0x0001A0u, 0x800001A4u, 1}, {0x0001A6u, 0x000001A6u, 218}, {0x0001A7u, 0x000001A7u, 1},
    {0x0001A9u, 0x000001A9u, 218}, {0x0001ACu, 0x000001ACu, 1}, {0x0001AEu, 0x000001AEu, 218},
    {0x0001AFu, 0x000001AFu, 1}, {0x0001B1u, 0x000001B2u, 217}, {0x0001B3u, 0x800001B5u, 1},
    {0x0001B7u, 0x000001B7u, 219}, {0x0001B8u, 0x000001B8u, 1}, {0x0001BCu, 0x000001BCu, 1},
    {0x0001C4u, 0x000001C4u, 2}, {0x0001C5u, 0x000001C5u, 1}, {0x0001C7u, 0x000001C7u, 2},
    {0x0001C8u, 0x000001C8u, 1}, {0x0001CAu, 0x000001CAu, 2}, {0x0001CBu, 0x800001DBu, 1},
    {0x0001DEu, 0x800001EEu, 1}, {0x0001F1u, 0x000001F1u, 2}, {0x0001F2u, 0x800001F4u, 1},
    {0x0001F6u, 0x000001F6u, -97}, {0x0001F7u, 0x000001F7u, -56}, {0x0001F8u, 0x8000021Eu, 1},
    {0x000220u, 0x00000220u, -130}, {0x000222u, 0x80000232u, 1}, {0x00023Au, 0x0000023Au, 10795},
    {0x00023Bu, 0x0000023Bu, 1}, {0x00023Du, 0x0000023Du, -163}, {0x00023Eu, 0x0000023Eu, 10792},
    {0x000241u, 0x00000241u, 1}, {0x000243u, 0x00000243u, -195}, {0x000244u, 0x00000244u, 69},
    {0x000245u, 0x00000245u, 71}, {0x000246u, 0x8000024Eu, 1}, {0x000370u, 0x80000372u, 1},
    {0x000376u, 0x00000376u, 1}, {0x00037Fu, 0x0000037Fu, 116}, {0x000386u, 0x00000386u, 38},
    {0x000388u, 0x0000038Au, 37}, {0x00038Cu, 0x0000038Cu, 64}, {0x00038Eu, 0x0000038Fu, 63},
    {0x000391u, 0x000003A1u, 32}, {0x0003A3u, 0x000003ABu, 32}, {0x0003CFu, 0x000003CFu, 8},
    {0x0003D8u, 0x800003EEu, 1}, {0x0003F4u, 0x000003F4u, -60}, {0x0003F7u, 0x000003F7u, 1},
    {0x0003F9u, 0x000003F9u, -7}, {0x0003FAu, 0x000003FAu, 1}, {0x0003FDu, 0x000003FFu, -130},
    {0x000400u, 0x0000040Fu, 80}, {0x000410u, 0x0000042Fu, 32}, {0x000460u, 0x80000480u, 1},
    {0x00048Au, 0x800004BEu, 1}, {0x0004C0u, 0x000004C0u, 15}, {0x0004C1u, 0x800004CDu, 1},
    {0x0004D0u, 0x8000052Eu, 1}, {0x000531u, 0x00000556u, 48}, {0x0010A0u, 0x000010C5u, 7264},
    {0x0010C7u, 0x000010C7u, 7264}, {0x0010CDu, 0x000010CDu, 7264}, {0x0013A0u, 0x000013EFu, 38864},
    {0x0013F0u, 0x000013F5u, 8}, {0x001C90u, 0x00001CBAu, -3008}, {0x001CBDu, 0x00001CBFu, -3008},
    {0x001E00u, 0x80001E94u, 1}, {0x001E9Eu, 0x00001E9Eu, -7615}, {0x001EA0u, 0x80001EFEu, 1},
    {0x001F08u, 0x00001F0Fu, -8}, {0x001F18u, 0x00001F1Du, -8}, {0x001F28u, 0x00001F2Fu, -8},
    {0x001F38u, 0x00001F3Fu, -8}, {0x001F48u, 0x00001F4Du, -8}, {0x001F59u, 0x80001F5Fu, -8},
    {0x001F68u, 0x00001F6Fu, -8}, {0x001F88u, 0x00001F8Fu, -8}, {0x001F98u, 0x00001F9Fu, -8},
    {0x001FA8u, 0x00001FAFu, -8}, {0x001FB8u, 0x00001FB9u, -8}, {0x001FBAu, 0x00001FBBu, -74},
    {0x001FBCu, 0x00001FBCu, -9}, {0x001FC8u, 0x00001FCBu, -86}, {0x001FCCu, 0x00001FCCu, -9},
    {0x001FD8u, 0x00001FD9u, -8}, {0x001FDAu, 0x00001FDBu, -100}, {0x001FE8u, 0x00001FE9u, -8},
    {0x001FEAu, 0x00001FEBu, -112}, {0x001FECu, 0x00001FECu, -7}, {0x001FF8u, 0x00001FF9u, -128},
    {0x001FFAu, 0x00001FFBu, -126}, {0x001FFCu, 0x00001FFCu, -9}, {0x002126u, 0x00002126u, -7517},
    {0x00212Au, 0x0000212Au, -8383}, {0x00212Bu, 0x0000212Bu, -8262}, {0x002132u, 0x00002132u, 28},
    {0x002160u, 0x0000216Fu, 16}, {0x002183u, 0x00002183u, 1}, {0x0024B6u, 0x000024CFu, 26},
    {0x002C00u, 0x00002C2Fu, 48}, {0x002C60u, 0x00002C60u, 1}, {0x002C62u, 0x00002C62u, -10743},
    {0x002C63u, 0x00002C63u, -3814}, {0x002C64u, 0x00002C64u, -10727}, {0x002C67u, 0x80002C6Bu, 1},
    {0x002C6Du, 0x00002C6Du, -10780}, {0x002C6Eu, 0x00002C6Eu, -10749}, {0x002C6Fu, 0x00002C6Fu, -10783},
    {0x002C70u, 0x00002C70u, -10782}, {0x002C72u, 0x00002C72u, 1}, {0x002C75u, 0x00002C75u, 1},
    {0x002C7Eu, 0x00002C7Fu, -10815}, {0x002C80u, 0x80002CE2u, 1}, {0x002CEBu, 0x80002CEDu, 1},
    {0x002CF2u, 0x00002CF2u, 1}, {0x00A640u, 0x8000A66Cu, 1}, {0x00A680u, 0x8000A69Au, 1},
    {0x00A722u, 0x8000A72Eu, 1}, {0x00A732u, 0x8000A76Eu, 1}, {0x00A779u, 0x8000A77Bu, 1},
    {0x00A77Du, 0x0000A77Du, -35332}, {0x00A77Eu, 0x8000A786u, 1}, {0x00A78Bu, 0x0000A78Bu, 1},
    {0x00A78Du, 0x0000A78Du, -42280}, {0x00A790u, 0x8000A792u, 1}, {0x00A796u, 0x8000A7A8u, 1},
    {0x00A7AAu, 0x0000A7AAu, -42308}, {0x00A7ABu, 0x0000A7ABu, -42319}, {0x00A7ACu, 0x0000A7ACu, -42315},
    {0x00A7ADu, 0x0000A7ADu, -42305}, {0x00A7AEu, 0x0000A7AEu, -42308}, {0x00A7B0u, 0x0000A7B0u, -42258},
    {0x00A7B1u, 0x0000A7B1u, -42282}, {0x00A7B2u, 0x0000A7B2u, -42261}, {0x00A7B3u, 0x0000A7B3u, 928},
    {0x00A7B4u, 0x8000A7C2u, 1}, {0x00A7C4u, 0x0000A7C4u, -48}, {0x00A7C5u, 0x0000A7C5u, -42307},
    {0x00A7C6u, 0x0000A7C6u, -35384}, {0x00A7C7u, 0x8000A7C9u, 1}, {0x00A7D0u, 0x0000A7D0u, 1},
    {0x00A7D6u, 0x8000A7D8u, 1}, {0x00A7F5u, 0x0000A7F5u, 1}, {0x00FF21u, 0x0000FF3Au, 32},
    {0x010400u, 0x00010427u, 40}, {0x0104B0u, 0x000104D3u, 40}, {0x010570u, 0x0001057Au, 39},
    {0x01057Cu, 0x0001058Au, 39}, {0x01058Cu, 0x00010592u, 39}, {0x010594u, 0x00010595u, 39},
    {0x010C80u, 0x00010CB2u, 64}, {0x0118A0u, 0x000118BFu, 32}, {0x016E40u, 0x00016E5Fu, 32},
    {0x01E900u, 0x0001E921u, 34},
};

__device__ __constant__ static const UnicodeCaseRun kUnicodeUpperDev[kNumUnicodeUpperRuns] = {
    {0x0000B5u, 0x000000B5u, 743}, {0x0000DFu, 0x000000DFu, 7615}, {0x0000E0u, 0x000000F6u, -32},
    {0x0000F8u, 0x000000FEu, -32}, {0x0000FFu, 0x000000FFu, 121}, {0x000101u, 0x8000012Fu, -1},
    {0x000131u, 0x00000131u, -232}, {0x000133u, 0x80000137u, -1}, {0x00013Au, 0x80000148u, -1},
    {0x00014Bu, 0x80000177u, -1}, {0x00017Au, 0x8000017Eu, -1}, {0x00017Fu, 0x0000017Fu, -300},
    {0x000180u, 0x00000180u, 195}, {0x000183u, 0x80000185u, -1}, {0x000188u, 0x00000188u, -1},
    {0x00018Cu, 0x0000018Cu, -1}, {0x000192u, 0x00000192u, -1}, {0x000195u, 0x00000195u, 97},
    {0x000199u, 0x00000199u, -1}, {0x00019Au, 0x0000019Au, 163}, {0x00019Eu, 0x0000019Eu, 130},
    {0x0001A1u, 0x800001A5u, -1}, {0x0001A8u, 0x000001A8u, -1}, {0x0001ADu, 0x000001ADu, -1},
    {0x0001B0u, 0x000001B0u, -1}, {0x0001B4u, 0x800001B6u, -1}, {0x0001B9u, 0x000001B9u, -1},
    {0x0001BDu, 0x000001BDu, -1}, {0x0001BFu, 0x000001BFu, 56}, {0x0001C5u, 0x000001C5u, -1},
    {0x0001C6u, 0x000001C6u, -2}, {0x0001C8u, 0x000001C8u, -1}, {0x0001C9u, 0x000001C9u, -2},
    {0x0001CBu, 0x000001CBu, -1}, {0x0001CCu, 0x000001CCu, -2}, {0x0001CEu, 0x800001DCu, -1},
    {0x0001DDu, 0x000001DDu, -79}, {0x0001DFu, 0x800001EFu, -1}, {0x0001F2u, 0x000001F2u, -1},
    {0x0001F3u, 0x000001F3u, -2}, {0x0001F5u, 0x000001F5u, -1}, {0x0001F9u, 0x8000021Fu, -1},
    {0x000223u, 0x80000233u, -1}, {0x00023Cu, 0x0000023Cu, -1}, {0x00023Fu, 0x00000240u, 10815},
    {0x000242u, 0x00000242u, -1}, {0x000247u, 0x8000024Fu, -1}, {0x000250u, 0x00000250u, 10783},
    {0x000251u, 0x00000251u, 10780}, {0x000252u, 0x00000252u, 10782}, {0x000253u, 0x00000253u, -210},
    {0x000254u, 0x00000254u, -206}, {0x000256u, 0x00000257u, -205}, {0x000259u, 0x00000259u, -202},
    {0x00025Bu, 0x0000025Bu, -203}, {0x00025Cu, 0x0000025Cu, 42319}, {0x000260u, 0x00000260u, -205},
    {0x000261u, 0x00000261u, 42315}, {0x000263u, 0x00000263u, -207}, {0x000265u, 0x00000265u, 42280},
    {0x000266u, 0x00000266u, 42308}, {0x000268u, 0x00000268u, -209}, {0x000269u, 0x00000269u, -211},
    {0x00026Au, 0x0000026Au, 42308}, {0x00026Bu, 0x0000026Bu, 10743}, {0x00026Cu, 0x0000026Cu, 42305},
    {0x00026Fu, 0x0000026Fu, -211}, {0x000271u, 0x00000271u, 10749}, {0x000272u, 0x00000272u, -213},
    {0x000275u, 0x00000275u, -214}, {0x00027Du, 0x0000027Du, 10727}, {0x000280u, 0x00000280u, -218},
    {0x000282u, 0x00000282u, 42307}, {0x000283u, 0x00000283u, -218}, {0x000287u, 0x00000287u, 42282},
    {0x000288u, 0x00000288u, -218}, {0x000289u, 0x00000289u, -69}, {0x00028Au, 0x0000028Bu, -217},
    {0x00028Cu, 0x0000028Cu, -71}, {0x000292u, 0x00000292u, -219}, {0x00029Du, 0x0000029Du, 42261},
    {0x00029Eu, 0x0000029Eu, 42258}, {0x000345u, 0x00000345u, 84}, {0x000371u, 0x80000373u, -1},
    {0x000377u, 0x00000377u, -1}, {0x00037Bu, 0x0000037Du, 130}, {0x0003ACu, 0x000003ACu, -38},
    {0x0003ADu, 0x000003AFu, -37}, {0x0003B1u, 0x000003C1u, -32}, {0x0003C2u, 0x000003C2u, -31},
    {0x0003C3u, 0x000003CBu, -32}, {0x0003CCu, 0x000003CCu, -64}, {0x0003CDu, 0x000003CEu, -63},
    {0x0003D0u, 0x000003D0u, -62}, {0x0003D1u, 0x000003D1u, -57}, {0x0003D5u, 0x000003D5u, -47},
    {0x0003D6u, 0x000003D6u, -54}, {0x0003D7u, 0x000003D7u, -8}, {0x0003D9u, 0x800003EFu, -1},
    {0x0003F0u, 0x000003F0u, -86}, {0x0003F1u, 0x000003F1u, -80}, {0x0003F2u, 0x000003F2u, 7},
    {0x0003F3u, 0x000003F3u, -116}, {0x0003F5u, 0x000003F5u, -96}, {0x0003F8u, 0x000003F8u, -1},
    {0x0003FBu, 0x000003FBu, -1}, {0x000430u, 0x0000044Fu, -32}, {0x000450u, 0x0000045Fu, -80},
    {0x000461u, 0x80000481u, -1}, {0x00048Bu, 0x800004BFu, -1}, {0x0004C2u, 0x800004CEu, -1},
    {0x0004CFu, 0x000004CFu, -15}, {0x0004D1u, 0x8000052Fu, -1}, {0x000561u, 0x00000586u, -48},
    {0x0010D0u, 0x000010FAu, 3008}, {0x0010FDu, 0x000010FFu, 3008}, {0x0013F8u, 0x000013FDu, -8},
    {0x001C80u, 0x00001C80u, -6254}, {0x001C81u, 0x00001C81u, -6253}, {0x001C82u, 0x00001C82u, -6244},
    {0x001C83u, 0x00001C84u, -6242}, {0x001C85u, 0x00001C85u, -6243}, {0x001C86u, 0x00001C86u, -6236},
    {0x001C87u, 0x00001C87u, -6181}, {0x001C88u, 0x00001C88u, 35266}, {0x001D79u, 0x00001D79u, 35332},
    {0x001D7Du, 0x00001D7Du, 3814}, {0x001D8Eu, 0x00001D8Eu, 35384}, {0x001E01u, 0x80001E95u, -1},
    {0x001E9Bu, 0x00001E9Bu, -59}, {0x001EA1u, 0x80001EFFu, -1}, {0x001F00u, 0x00001F07u, 8},
    {0x001F10u, 0x00001F15u, 8}, {0x001F20u, 0x00001F27u, 8}, {0x001F30u, 0x00001F37u, 8},
    {0x001F40u, 0x00001F45u, 8}, {0x001F51u, 0x80001F57u, 8}, {0x001F60u, 0x00001F67u, 8},
    {0x001F70u, 0x00001F71u, 74}, {0x001F72u, 0x00001F75u, 86}, {0x001F76u, 0x00001F77u, 100},
    {0x001F78u, 0x00001F79u, 128}, {0x001F7Au, 0x00001F7Bu, 112}, {0x001F7Cu, 0x00001F7Du, 126},
    {0x001F80u, 0x00001F87u, 8}, {0x001F90u, 0x00001F97u, 8}, {0x001FA0u, 0x00001FA7u, 8},
    {0x001FB0u, 0x00001FB1u, 8}, {0x001FB3u, 0x00001FB3u, 9}, {0x001FBEu, 0x00001FBEu, -7205},
    {0x001FC3u, 0x00001FC3u, 9}, {0x001FD0u, 0x00001FD1u, 8}, {0x001FE0u, 0x00001FE1u, 8},
    {0x001FE5u, 0x00001FE5u, 7}, {0x001FF3u, 0x00001FF3u, 9}, {0x00214Eu, 0x0000214Eu, -28},
    {0x002170u, 0x0000217Fu, -16}, {0x002184u, 0x00002184u, -1}, {0x0024D0u, 0x000024E9u, -26},
    {0x002C30u, 0x00002C5Fu, -48}, {0x002C61u, 0x00002C61u, -1}, {0x002C65u, 0x00002C65u, -10795},
    {0x002C66u, 0x00002C66u, -10792}, {0x002C68u, 0x80002C6Cu, -1}, {0x002C73u, 0x00002C73u, -1},
    {0x002C76u, 0x00002C76u, -1}, {0x002C81u, 0x80002CE3u, -1}, {0x002CECu, 0x80002CEEu, -1},
    {0x002CF3u, 0x00002CF3u, -1}, {0x002D00u, 0x00002D25u, -7264}, {0x002D27u, 0x00002D27u, -7264},
    {0x002D2Du, 0x00002D2Du, -7264}, {0x00A641u, 0x8000A66Du, -1}, {0x00A681u, 0x8000A69Bu, -1},
    {0x00A723u, 0x8000A72Fu, -1}, {0x00A733u, 0x8000A76Fu, -1}, {0x00A77Au, 0x8000A77Cu, -1},
    {0x00A77Fu, 0x8000A787u, -1}, {0x00A78Cu, 0x0000A78Cu, -1}, {0x00A791u, 0x8000A793u, -1},
    {0x00A794u, 0x0000A794u, 48}, {0x00A797u, 0x8000A7A9u, -1}, {0x00A7B5u, 0x8000A7C3u, -1},
    {0x00A7C8u, 0x8000A7CAu, -1}, {0x00A7D1u, 0x0000A7D1u, -1}, {0x00A7D7u, 0x8000A7D9u, -1},
    {0x00A7F6u, 0x0000A7F6u, -1}, {0x00AB53u, 0x0000AB53u, -928}, {0x00AB70u, 0x0000ABBFu, -38864},
    {0x00FF41u, 0x0000FF5Au, -32}, {0x010428u, 0x0001044Fu, -40}, {0x0104D8u, 0x000104FBu, -40},
    {0x010597u, 0x000105A1u, -39}, {0x0105A3u, 0x000105B1u, -39}, {0x0105B3u, 0x000105B9u, -39},
    {0x0105BBu, 0x000105BCu, -39}, {0x010CC0u, 0x00010CF2u, -64}, {0x0118C0u, 0x000118DFu, -32},
    {0x016E60u, 0x00016E7Fu, -32}, {0x01E922u, 0x0001E943u, -34},
};
#endif

template <bool ToUpper>
TENZZA_UTF8_HD uint32_t LookupUnicodeCase(uint32_t cp) {
    if (cp < 0x80u) {
        if constexpr (ToUpper) {
            return (cp >= static_cast<uint32_t>('a') && cp <= static_cast<uint32_t>('z'))
                       ? (cp - 32u)
                       : cp;
        } else {
            return (cp >= static_cast<uint32_t>('A') && cp <= static_cast<uint32_t>('Z'))
                       ? (cp + 32u)
                       : cp;
        }
    }
    // O(1) register-only fast paths for Cyrillic core and verified uncased BMP blocks.
    if (cp >= 0x0400u && cp <= 0x045Fu) {
        if constexpr (ToUpper) {
            if (cp >= 0x0430u && cp <= 0x044Fu) return cp - 32u;
            if (cp >= 0x0450u) return cp - 80u;
            return cp;
        } else {
            if (cp >= 0x0410u && cp <= 0x042Fu) return cp + 32u;
            if (cp <= 0x040Fu) return cp + 80u;
            return cp;
        }
    }
    if ((cp >= 0x2000u && cp <= 0x20FFu) || (cp >= 0x2E00u && cp <= 0xA63Fu) ||
        (cp >= 0xAC00u && cp <= 0xFEFFu)) {
        return cp;
    }
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    const UnicodeCaseRun *table = ToUpper ? kUnicodeUpperDev : kUnicodeLowerDev;
#else
    const UnicodeCaseRun *table = ToUpper ? kUnicodeUpperHost : kUnicodeLowerHost;
#endif
    int32_t lo = 0;
    int32_t hi = (ToUpper ? kNumUnicodeUpperRuns : kNumUnicodeLowerRuns) - 1;
    while (lo <= hi) {
        const int32_t mid = lo + ((hi - lo) >> 1);
        const UnicodeCaseRun r = table[mid];
        const uint32_t end_cp = r.end_and_step2 & 0x7FFFFFFFu;
        if (cp < r.start) {
            hi = mid - 1;
        } else if (cp > end_cp) {
            lo = mid + 1;
        } else {
            const bool step2 = (r.end_and_step2 & 0x80000000u) != 0u;
            if (!step2 || (((cp - r.start) & 1u) == 0u)) {
                return static_cast<uint32_t>(static_cast<int32_t>(cp) + r.delta);
            }
            return cp;
        }
    }
    return cp;
}

TENZZA_UTF8_HD uint32_t Utf8CodepointBytes(uint32_t cp) {
    if (cp <= 0x7Fu) return 1u;
    if (cp <= 0x7FFu) return 2u;
    if (cp <= 0xFFFFu) return 3u;
    return 4u;
}

TENZZA_UTF8_HD uint32_t WriteUtf8Codepoint(uint8_t *__restrict__ dp, uint32_t cp) {
    if (cp <= 0x7Fu) {
        dp[0] = static_cast<uint8_t>(cp);
        return 1u;
    }
    if (cp <= 0x7FFu) {
        dp[0] = static_cast<uint8_t>(0xC0u | (cp >> 6u));
        dp[1] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 2u;
    }
    if (cp <= 0xFFFFu) {
        dp[0] = static_cast<uint8_t>(0xE0u | (cp >> 12u));
        dp[1] = static_cast<uint8_t>(0x80u | ((cp >> 6u) & 0x3Fu));
        dp[2] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
        return 3u;
    }
    dp[0] = static_cast<uint8_t>(0xF0u | (cp >> 18u));
    dp[1] = static_cast<uint8_t>(0x80u | ((cp >> 12u) & 0x3Fu));
    dp[2] = static_cast<uint8_t>(0x80u | ((cp >> 6u) & 0x3Fu));
    dp[3] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
    return 4u;
}

// Register-only UTF-8 validator and codepoint counter for LENGTH(LOWER/UPPER(...)).
// Every valid Unicode codepoint U+0000..U+10FFFF maps 1-to-1 under utf8proc LOWER/UPPER, so
// codepoint length equals validated UTF-8 codepoint count with zero global-memory LUT reads.
template <bool ToUpper>
TENZZA_UTF8_HD bool MeasureUtf8CaseCpsFastDev(const uint8_t *p, uint32_t len, uint32_t &cps_out) {
    uint32_t i = 0u;
    uint32_t cnt = 0u;
    while (i < len) {
        const uint8_t b0 = p[i];
        if (b0 < 0x80u) {
            if (i + 8u <= len) {
                uint64_t w = 0ULL;
                __builtin_memcpy(&w, p + i, 8u);
                if ((w & 0x8080808080808080ULL) == 0ULL) {
                    i += 8u;
                    cnt += 8u;
                    continue;
                }
            }
            ++i;
            ++cnt;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= len || (p[i + 1u] & 0xC0u) != 0x80u) return false;
            i += 2u;
            ++cnt;
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= len) return false;
            const uint8_t b1 = p[i + 1u];
            const uint8_t b2 = p[i + 2u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if ((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 >= 0xA0u)) return false;
            i += 3u;
            ++cnt;
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= len) return false;
            const uint8_t b1 = p[i + 1u];
            const uint8_t b2 = p[i + 2u];
            const uint8_t b3 = p[i + 3u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                return false;
            }
            if ((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 >= 0x90u)) return false;
            i += 4u;
            ++cnt;
            continue;
        }
        return false;
    }
    cps_out = cnt;
    return true;
}

// Validates valid UTF-8 and computes exact output byte length for full-Unicode LOWER/UPPER.
// Returns true on valid UTF-8; returns false ONLY on malformed/overlong/surrogate byte sequences.
// Uses O(1) register checks for all invariant UTF-8 byte-length ranges (zero LUT reads on ASCII,
// Cyrillic, Greek, Latin-1, CJK, Hangul, Kana, punctuation, and all 4-byte supplementary planes).
template <bool ToUpper>
TENZZA_UTF8_HD bool MeasureUtf8CaseSpan(const uint8_t *p, uint32_t len, uint32_t &out_len) {
    uint32_t i = 0u;
    uint32_t acc = 0u;
    while (i < len) {
        const uint8_t b0 = p[i];
        if (b0 < 0x80u) {
            if (i + 8u <= len) {
                uint64_t w = 0ULL;
                __builtin_memcpy(&w, p + i, 8u);
                if ((w & 0x8080808080808080ULL) == 0ULL) {
                    i += 8u;
                    acc += 8u;
                    continue;
                }
            }
            ++i;
            ++acc;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= len) return false;
            const uint8_t b1 = p[i + 1u];
            if ((b1 & 0xC0u) != 0x80u) return false;
            if constexpr (!ToUpper) {
                // Only U+0130 (C4 B0 -> 1B) and U+023A/U+023E (C8 BA/BE -> 3B) change byte length.
                if (b0 == 0xC4u && b1 == 0xB0u) acc += 1u;
                else if (b0 == 0xC8u && (b1 == 0xBAu || b1 == 0xBEu)) acc += 3u;
                else acc += 2u;
            } else {
                if (b0 > 0xCAu) {
                    acc += 2u;
                } else {
                    const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                                        static_cast<uint32_t>(b1 & 0x3Fu);
                    if (cp == 0x00DFu || cp == 0x0131u || cp == 0x017Fu ||
                        (cp >= 0x023Fu && cp <= 0x029Eu)) {
                        acc += Utf8CodepointBytes(LookupUnicodeCase<true>(cp));
                    } else {
                        acc += 2u;
                    }
                }
            }
            i += 2u;
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 2u >= len) return false;
            const uint8_t b1 = p[i + 1u];
            const uint8_t b2 = p[i + 2u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u) return false;
            if (b0 == 0xE0u && b1 < 0xA0u) return false;
            if (b0 == 0xEDu && b1 >= 0xA0u) return false;
            if constexpr (!ToUpper) {
                if (b0 != 0xE1u && b0 != 0xE2u && b0 != 0xEAu) {
                    acc += 3u;
                } else {
                    const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                                        (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                                        static_cast<uint32_t>(b2 & 0x3Fu);
                    if (cp == 0x1E9Eu || (cp >= 0x2126u && cp <= 0x212Bu) ||
                        (cp >= 0x2C62u && cp <= 0x2C7Fu) || (cp >= 0xA78Du && cp <= 0xA7C5u)) {
                        acc += Utf8CodepointBytes(LookupUnicodeCase<false>(cp));
                    } else {
                        acc += 3u;
                    }
                }
            } else {
                if (b0 != 0xE1u && b0 != 0xE2u) {
                    acc += 3u;
                } else {
                    const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                                        (static_cast<uint32_t>(b1 & 0x3Fu) << 6u) |
                                        static_cast<uint32_t>(b2 & 0x3Fu);
                    acc += ((cp >= 0x1C80u && cp <= 0x1C87u) || cp == 0x1FBEu || cp == 0x2C65u ||
                            cp == 0x2C66u)
                               ? 2u
                               : 3u;
                }
            }
            i += 3u;
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 3u >= len) return false;
            const uint8_t b1 = p[i + 1u];
            const uint8_t b2 = p[i + 2u];
            const uint8_t b3 = p[i + 3u];
            if ((b1 & 0xC0u) != 0x80u || (b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) {
                return false;
            }
            if (b0 == 0xF0u && b1 < 0x90u) return false;
            if (b0 == 0xF4u && b1 >= 0x90u) return false;
            acc += 4u;
            i += 4u;
            continue;
        }
        return false;
    }
    out_len = acc;
    return true;
}

// Case-folds validated UTF-8 starting at `sp` into `dp[0..out_len-1]`, stopping when `out_len`
// output bytes have been written. Because every 1-to-1 codepoint mapping produces >= 1 UTF-8 byte,
// reaching `out_len` consumes the exact validated source span with zero out-of-bounds reads.
template <bool ToUpper>
TENZZA_UTF8_HD void CopyUtf8CaseSpanByOutLen(uint8_t *__restrict__ dp,
                                           const uint8_t *__restrict__ sp,
                                           uint32_t out_len) {
    uint32_t si = 0u;
    uint32_t di = 0u;
    while (di < out_len) {
        const uint8_t b0 = sp[si];
        if (b0 < 0x80u) {
            if constexpr (ToUpper) {
                dp[di] = (b0 >= static_cast<uint8_t>('a') && b0 <= static_cast<uint8_t>('z'))
                             ? static_cast<uint8_t>(b0 ^ 0x20u)
                             : b0;
            } else {
                dp[di] = (b0 >= static_cast<uint8_t>('A') && b0 <= static_cast<uint8_t>('Z'))
                             ? static_cast<uint8_t>(b0 | 0x20u)
                             : b0;
            }
            ++si;
            ++di;
            continue;
        }
        uint32_t cp = 0u;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) |
                 static_cast<uint32_t>(sp[si + 1u] & 0x3Fu);
            si += 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                 (static_cast<uint32_t>(sp[si + 1u] & 0x3Fu) << 6u) |
                 static_cast<uint32_t>(sp[si + 2u] & 0x3Fu);
            si += 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            cp = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                 (static_cast<uint32_t>(sp[si + 1u] & 0x3Fu) << 12u) |
                 (static_cast<uint32_t>(sp[si + 2u] & 0x3Fu) << 6u) |
                 static_cast<uint32_t>(sp[si + 3u] & 0x3Fu);
            si += 4u;
        } else {
            dp[di++] = b0;
            ++si;
            continue;
        }
        di += WriteUtf8Codepoint(dp + di, LookupUnicodeCase<ToUpper>(cp));
    }
}

// ---------------------------------------------------------------------------
// Shared UTF-8 Codepoint Decoding, 2-Arg TRIM_CHARS, and LEFT_UTF8 / RIGHT_UTF8
// ---------------------------------------------------------------------------

// Decodes one valid UTF-8 codepoint starting at p[0..len-1].
// Returns byte length (1..4) on success, or 0 on invalid/truncated UTF-8.
TENZZA_UTF8_HD uint32_t DecodeUtf8CodepointForward(const uint8_t *p,
                                                                        uint32_t len,
                                                                        uint32_t &cp_out) {
    if (len == 0u) return 0u;
    const uint8_t b0 = p[0];
    if (b0 < 0x80u) {
        cp_out = static_cast<uint32_t>(b0);
        return 1u;
    }
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (len < 2u || (p[1] & 0xC0u) != 0x80u) return 0u;
        cp_out = (static_cast<uint32_t>(b0 & 0x1Fu) << 6u) | static_cast<uint32_t>(p[1] & 0x3Fu);
        return 2u;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (len < 3u || (p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u) return 0u;
        if (b0 == 0xE0u && p[1] < 0xA0u) return 0u;
        if (b0 == 0xEDu && p[1] >= 0xA0u) return 0u;
        cp_out = (static_cast<uint32_t>(b0 & 0x0Fu) << 12u) |
                 (static_cast<uint32_t>(p[1] & 0x3Fu) << 6u) | static_cast<uint32_t>(p[2] & 0x3Fu);
        return 3u;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (len < 4u || (p[1] & 0xC0u) != 0x80u || (p[2] & 0xC0u) != 0x80u ||
            (p[3] & 0xC0u) != 0x80u) {
            return 0u;
        }
        if (b0 == 0xF0u && p[1] < 0x90u) return 0u;
        if (b0 == 0xF4u && p[1] > 0x8Fu) return 0u;
        cp_out = (static_cast<uint32_t>(b0 & 0x07u) << 18u) |
                 (static_cast<uint32_t>(p[1] & 0x3Fu) << 12u) |
                 (static_cast<uint32_t>(p[2] & 0x3Fu) << 6u) | static_cast<uint32_t>(p[3] & 0x3Fu);
        return 4u;
    }
    return 0u;
}

// Decodes one valid UTF-8 codepoint ending at p[end_pos - 1].
// Returns byte length (1..4) on success, or 0 on invalid/truncated UTF-8.
TENZZA_UTF8_HD uint32_t DecodeUtf8CodepointBackward(const uint8_t *p,
                                                                         uint32_t end_pos,
                                                                         uint32_t &cp_out) {
    if (end_pos == 0u) return 0u;
    const uint8_t bl = p[end_pos - 1u];
    if (bl < 0x80u) {
        cp_out = static_cast<uint32_t>(bl);
        return 1u;
    }
    uint32_t back = 1u;
    while (back < 4u && back < end_pos && (p[end_pos - back] & 0xC0u) == 0x80u) {
        ++back;
    }
    if ((p[end_pos - back] & 0xC0u) == 0x80u) return 0u;
    const uint32_t dec = DecodeUtf8CodepointForward(p + (end_pos - back), back, cp_out);
    return (dec == back) ? back : 0u;
}

// Compact host-prepared character set descriptor for 2-arg TRIM / LTRIM / RTRIM.
struct TrimCharsSpec {
    uint64_t ascii_lo = 0ULL;
    uint64_t ascii_hi = 0ULL;
    uint32_t num_mb = 0u;
    uint8_t has_ascii = 0u;
    uint8_t _pad[3]{};
    uint32_t mb_cps[kMaxTrimMultiByteCps]{};
};

inline bool PrepareTrimCharsHost(const uint8_t *bytes, uint32_t len, TrimCharsSpec &out) {
    out = TrimCharsSpec{};
    if (len == 0u) return true;
    if (!bytes) return false;
    uint32_t i = 0u;
    while (i < len) {
        uint32_t cp = 0u;
        const uint32_t step = DecodeUtf8CodepointForward(bytes + i, len - i, cp);
        if (step == 0u) return false;
        if (cp < 64u) {
            out.ascii_lo |= (1ULL << cp);
            out.has_ascii = 1u;
        } else if (cp < 128u) {
            out.ascii_hi |= (1ULL << (cp - 64u));
            out.has_ascii = 1u;
        } else {
            bool exists = false;
            for (uint32_t k = 0u; k < out.num_mb; ++k) {
                if (out.mb_cps[k] == cp) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                if (out.num_mb >= kMaxTrimMultiByteCps) return false;
                out.mb_cps[out.num_mb++] = cp;
            }
        }
        i += step;
    }
    return true;
}

TENZZA_UTF8_HD bool TrimCharsContains(const TrimCharsSpec &spec, uint32_t cp) {
    if (cp < 64u) return ((spec.ascii_lo >> cp) & 1ULL) != 0ULL;
    if (cp < 128u) return ((spec.ascii_hi >> (cp - 64u)) & 1ULL) != 0ULL;
    for (uint32_t k = 0u; k < spec.num_mb; ++k) {
        if (spec.mb_cps[k] == cp) return true;
    }
    return false;
}

TENZZA_UTF8_HD void ComputeTrimCharsSpan(const uint8_t *p, uint32_t len,
                                                              const TrimCharsSpec &spec,
                                                              bool trim_left, bool trim_right,
                                                              uint32_t &rel_off,
                                                              uint32_t &out_len) {
    if (len == 0u || (spec.has_ascii == 0u && spec.num_mb == 0u)) {
        rel_off = 0u;
        out_len = len;
        return;
    }
    uint32_t s = 0u;
    uint32_t e = len;
    if (spec.num_mb == 0u) {
        // Pure-ASCII trim set: UTF-8 continuation/lead bytes are always >= 0x80, so byte scan is exact.
        if (trim_left) {
            while (s < e) {
                const uint8_t b = p[s];
                if (b >= 128u) break;
                const bool hit = (b < 64u) ? (((spec.ascii_lo >> b) & 1ULL) != 0ULL)
                                           : (((spec.ascii_hi >> (b - 64u)) & 1ULL) != 0ULL);
                if (!hit) break;
                ++s;
            }
        }
        if (trim_right) {
            while (e > s) {
                const uint8_t b = p[e - 1u];
                if (b >= 128u) break;
                const bool hit = (b < 64u) ? (((spec.ascii_lo >> b) & 1ULL) != 0ULL)
                                           : (((spec.ascii_hi >> (b - 64u)) & 1ULL) != 0ULL);
                if (!hit) break;
                --e;
            }
        }
    } else {
        if (trim_left) {
            while (s < e) {
                uint32_t cp = 0u;
                const uint32_t adv = DecodeUtf8CodepointForward(p + s, e - s, cp);
                if (adv == 0u || !TrimCharsContains(spec, cp)) break;
                s += adv;
            }
        }
        if (trim_right) {
            while (e > s) {
                uint32_t cp = 0u;
                const uint32_t dec = DecodeUtf8CodepointBackward(p + s, e - s, cp);
                if (dec == 0u || !TrimCharsContains(spec, cp)) break;
                e -= dec;
            }
        }
    }
    rel_off = s;
    out_len = e - s;
}

// Single-pass DuckDB 1.3.0 LEFT(s, n) / RIGHT(s, n) UTF-8 codepoint span computation.
// Supports positive, zero, and negative n (overflow-safe including INT64_MIN).
TENZZA_UTF8_HD void ComputeLeftRightSpanUtf8(const uint8_t *p,
                                                                  uint32_t byte_len, int64_t n,
                                                                  bool is_right, uint32_t &rel_off,
                                                                  uint32_t &out_len) {
    rel_off = 0u;
    out_len = 0u;
    if (byte_len == 0u || n == 0) return;

    if (!is_right) {
        if (n > 0) {
            const uint64_t keep = static_cast<uint64_t>(n);
            if (keep >= static_cast<uint64_t>(byte_len)) {
                rel_off = 0u;
                out_len = byte_len;
                return;
            }
            uint64_t cp = 0ULL;
            for (uint32_t i = 0u; i < byte_len; ++i) {
                if ((p[i] & 0xC0u) != 0x80u) {
                    if (cp == keep) {
                        rel_off = 0u;
                        out_len = i;
                        return;
                    }
                    ++cp;
                }
            }
            rel_off = 0u;
            out_len = byte_len;
            return;
        }
        // LEFT(s, n < 0): drop last |n| codepoints.
        const uint64_t drop = static_cast<uint64_t>(-(n + 1)) + 1ULL;
        if (drop >= static_cast<uint64_t>(byte_len)) return;
        uint64_t cp = 0ULL;
        for (uint32_t i = byte_len; i > 0u;) {
            --i;
            if ((p[i] & 0xC0u) != 0x80u) {
                ++cp;
                if (cp == drop) {
                    rel_off = 0u;
                    out_len = i;
                    return;
                }
            }
        }
        return;
    }

    // RIGHT(s, n)
    if (n > 0) {
        const uint64_t keep = static_cast<uint64_t>(n);
        if (keep >= static_cast<uint64_t>(byte_len)) {
            rel_off = 0u;
            out_len = byte_len;
            return;
        }
        uint64_t cp = 0ULL;
        for (uint32_t i = byte_len; i > 0u;) {
            --i;
            if ((p[i] & 0xC0u) != 0x80u) {
                ++cp;
                if (cp == keep) {
                    rel_off = i;
                    out_len = byte_len - i;
                    return;
                }
            }
        }
        rel_off = 0u;
        out_len = byte_len;
        return;
    }
    // RIGHT(s, n < 0): drop first |n| codepoints.
    const uint64_t drop = static_cast<uint64_t>(-(n + 1)) + 1ULL;
    if (drop >= static_cast<uint64_t>(byte_len)) return;
    uint64_t cp = 0ULL;
    for (uint32_t i = 0u; i < byte_len; ++i) {
        if ((p[i] & 0xC0u) != 0x80u) {
            if (cp == drop) {
                rel_off = i;
                out_len = byte_len - i;
                return;
            }
            ++cp;
        }
    }
}

// Exact DuckDB 1.3.0 default 1-arg trim/ltrim/rtrim whitespace matchers (17 Unicode Zs codepoints:
// U+0020, U+00A0, U+1680, U+2000..U+200A, U+202F, U+205F, U+3000).
TENZZA_UTF8_HD uint32_t MatchUtf8ZsLeft(const uint8_t *p, uint32_t len) {
    const uint8_t b0 = p[0];
    if (b0 == 0x20u) return 1u;
    if (b0 < 0xC2u || b0 > 0xE3u) return 0u;
    if (b0 == 0xC2u) return (len >= 2u && p[1] == 0xA0u) ? 2u : 0u;
    if (len < 3u) return 0u;
    const uint8_t b1 = p[1], b2 = p[2];
    if (b0 == 0xE1u) return (b1 == 0x9Au && b2 == 0x80u) ? 3u : 0u;
    if (b0 == 0xE2u) {
        if (b1 == 0x80u && ((b2 >= 0x80u && b2 <= 0x8Au) || b2 == 0xAFu)) return 3u;
        if (b1 == 0x81u && b2 == 0x9Fu) return 3u;
        return 0u;
    }
    if (b0 == 0xE3u) return (b1 == 0x80u && b2 == 0x80u) ? 3u : 0u;
    return 0u;
}

TENZZA_UTF8_HD uint32_t MatchUtf8ZsRight(const uint8_t *p, uint32_t end_pos) {
    const uint8_t bl = p[end_pos - 1u];
    if (bl == 0x20u) return 1u;
    if (bl < 0x80u) return 0u;
    if (bl == 0xA0u && end_pos >= 2u && p[end_pos - 2u] == 0xC2u) return 2u;
    if (end_pos < 3u) return 0u;
    const uint8_t b0 = p[end_pos - 3u], b1 = p[end_pos - 2u];
    if (b0 == 0xE1u && b1 == 0x9Au && bl == 0x80u) return 3u;
    if (b0 == 0xE2u) {
        if (b1 == 0x80u && ((bl >= 0x80u && bl <= 0x8Au) || bl == 0xAFu)) return 3u;
        if (b1 == 0x81u && bl == 0x9Fu) return 3u;
        return 0u;
    }
    if (b0 == 0xE3u && b1 == 0x80u && bl == 0x80u) return 3u;
    return 0u;
}

TENZZA_UTF8_HD void ComputeTrimWsSpan(const uint8_t *p, uint32_t byte_len,
                                    bool trim_left, bool trim_right,
                                    uint32_t &rel_off, uint32_t &out_len) {
    uint32_t s = 0u, e = byte_len;
    if (trim_left) {
        while (s < e) {
            const uint32_t adv = MatchUtf8ZsLeft(p + s, e - s);
            if (adv == 0u) break;
            s += adv;
        }
    }
    if (trim_right) {
        while (e > s) {
            const uint32_t dec = MatchUtf8ZsRight(p + s, e - s);
            if (dec == 0u) break;
            e -= dec;
        }
    }
    rel_off = s;
    out_len = e - s;
}

} // namespace tenzza::string::utf8_case
