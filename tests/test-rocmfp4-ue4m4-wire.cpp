#include "ggml.h"
#include "../ggml/rocmfp4/rocmfp4.h"
#include "../src/llama-ext.h"

// The 10 cases below are the UE4M4 FAST subset of the sealed Phase-F1 corpus.
// Full-corpus SHA-256: d2751d9f87a0ea94a4c70257d31811d86c15ca785ec05b47aede075a3758c901.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

struct f1_oracle_case {
    const char * name;
    int type_id;
    size_t block_bytes;
    uint32_t input_bits[32];
    uint8_t wire[18];
    uint32_t output_bits[32];
};

static const f1_oracle_case oracle_cases[] = {
{
        "q4_ue4m4_fast:zeros_signed", 46, 17,
        {
            UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000),
            UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000),
            UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000),
            UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000), UINT32_C(0x00000000), UINT32_C(0x80000000),
        },
        { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 },
        {
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000),
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000),
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000),
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000),
        },
    },
{
        "q4_ue4m4_fast:c10_exact", 46, 17,
        {
            UINT32_C(0x00000000), UINT32_C(0x3d000000), UINT32_C(0x3d800000), UINT32_C(0x3dc00000), UINT32_C(0x3e000000), UINT32_C(0x3e400000), UINT32_C(0x3e800000), UINT32_C(0x3ea00000),
            UINT32_C(0x00000000), UINT32_C(0xbd000000), UINT32_C(0xbd800000), UINT32_C(0xbdc00000), UINT32_C(0xbe000000), UINT32_C(0xbe400000), UINT32_C(0xbe800000), UINT32_C(0xbea00000),
            UINT32_C(0x00000000), UINT32_C(0x3d000000), UINT32_C(0x3d800000), UINT32_C(0x3dc00000), UINT32_C(0x3e000000), UINT32_C(0x3e400000), UINT32_C(0x3e800000), UINT32_C(0x3ea00000),
            UINT32_C(0x00000000), UINT32_C(0xbd000000), UINT32_C(0xbd800000), UINT32_C(0xbdc00000), UINT32_C(0xbe000000), UINT32_C(0xbe400000), UINT32_C(0xbe800000), UINT32_C(0xbea00000),
        },
        { 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x00, 0x99, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff, 0x30, 0x00 },
        {
            UINT32_C(0x00000000), UINT32_C(0x3d000000), UINT32_C(0x3d800000), UINT32_C(0x3dc00000), UINT32_C(0x3e000000), UINT32_C(0x3e400000), UINT32_C(0x3e800000), UINT32_C(0x3ea00000),
            UINT32_C(0x00000000), UINT32_C(0xbd000000), UINT32_C(0xbd800000), UINT32_C(0xbdc00000), UINT32_C(0xbe000000), UINT32_C(0xbe400000), UINT32_C(0xbe800000), UINT32_C(0xbea00000),
            UINT32_C(0x00000000), UINT32_C(0x3d000000), UINT32_C(0x3d800000), UINT32_C(0x3dc00000), UINT32_C(0x3e000000), UINT32_C(0x3e400000), UINT32_C(0x3e800000), UINT32_C(0x3ea00000),
            UINT32_C(0x00000000), UINT32_C(0xbd000000), UINT32_C(0xbd800000), UINT32_C(0xbdc00000), UINT32_C(0xbe000000), UINT32_C(0xbe400000), UINT32_C(0xbe800000), UINT32_C(0xbea00000),
        },
    },
{
        "q4_ue4m4_fast:rz5_specials", 46, 17,
        {
            UINT32_C(0x3dcccccd), UINT32_C(0xbdcccccd), UINT32_C(0x3da3d70a), UINT32_C(0xbda3d70a), UINT32_C(0x3df5c28f), UINT32_C(0xbdf5c28f), UINT32_C(0x00000000), UINT32_C(0x3ca3d70a),
            UINT32_C(0x3dcccccd), UINT32_C(0xbdcccccd), UINT32_C(0x3da3d70a), UINT32_C(0xbda3d70a), UINT32_C(0x3df5c28f), UINT32_C(0xbdf5c28f), UINT32_C(0x00000000), UINT32_C(0x3ca3d70a),
            UINT32_C(0x3dcccccd), UINT32_C(0xbdcccccd), UINT32_C(0x3da3d70a), UINT32_C(0xbda3d70a), UINT32_C(0x3df5c28f), UINT32_C(0xbdf5c28f), UINT32_C(0x00000000), UINT32_C(0x3ca3d70a),
            UINT32_C(0x3dcccccd), UINT32_C(0xbdcccccd), UINT32_C(0x3da3d70a), UINT32_C(0xbda3d70a), UINT32_C(0x3df5c28f), UINT32_C(0xbdf5c28f), UINT32_C(0x00000000), UINT32_C(0x3ca3d70a),
        },
        { 0x66, 0xee, 0x55, 0xdd, 0x77, 0xff, 0x00, 0x22, 0x66, 0xee, 0x55, 0xdd, 0x77, 0xff, 0x00, 0x22, 0x19, 0x00 },
        {
            UINT32_C(0x3dc80000), UINT32_C(0xbdc80000), UINT32_C(0x3d960000), UINT32_C(0xbd960000), UINT32_C(0x3dfa0000), UINT32_C(0xbdfa0000), UINT32_C(0x00000000), UINT32_C(0x3cc80000),
            UINT32_C(0x3dc80000), UINT32_C(0xbdc80000), UINT32_C(0x3d960000), UINT32_C(0xbd960000), UINT32_C(0x3dfa0000), UINT32_C(0xbdfa0000), UINT32_C(0x00000000), UINT32_C(0x3cc80000),
            UINT32_C(0x3dc80000), UINT32_C(0xbdc80000), UINT32_C(0x3d960000), UINT32_C(0xbd960000), UINT32_C(0x3dfa0000), UINT32_C(0xbdfa0000), UINT32_C(0x00000000), UINT32_C(0x3cc80000),
            UINT32_C(0x3dc80000), UINT32_C(0xbdc80000), UINT32_C(0x3d960000), UINT32_C(0xbd960000), UINT32_C(0x3dfa0000), UINT32_C(0xbdfa0000), UINT32_C(0x00000000), UINT32_C(0x3cc80000),
        },
    },
{
        "q4_ue4m4_fast:midpoint_mix", 46, 17,
        {
            UINT32_C(0x3c000000), UINT32_C(0xbc000000), UINT32_C(0x3cc00000), UINT32_C(0xbcc00000), UINT32_C(0x3d200000), UINT32_C(0xbd200000), UINT32_C(0x3d600000), UINT32_C(0xbd600000),
            UINT32_C(0x3d900000), UINT32_C(0xbd900000), UINT32_C(0x3da00000), UINT32_C(0xbda00000), UINT32_C(0x3de00000), UINT32_C(0xbde00000), UINT32_C(0x3e100000), UINT32_C(0xbe100000),
            UINT32_C(0x3c000000), UINT32_C(0xbc000000), UINT32_C(0x3cc00000), UINT32_C(0xbcc00000), UINT32_C(0x3d200000), UINT32_C(0xbd200000), UINT32_C(0x3d600000), UINT32_C(0xbd600000),
            UINT32_C(0x3d900000), UINT32_C(0xbd900000), UINT32_C(0x3da00000), UINT32_C(0xbda00000), UINT32_C(0x3de00000), UINT32_C(0xbde00000), UINT32_C(0x3e100000), UINT32_C(0xbe100000),
        },
        { 0x00, 0x00, 0x11, 0x99, 0x22, 0xaa, 0x33, 0xbb, 0x44, 0xcc, 0x44, 0xcc, 0x55, 0xdd, 0x66, 0xee, 0x23, 0x00 },
        {
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x3c980000), UINT32_C(0xbc980000), UINT32_C(0x3d180000), UINT32_C(0xbd180000), UINT32_C(0x3d640000), UINT32_C(0xbd640000),
            UINT32_C(0x3d980000), UINT32_C(0xbd980000), UINT32_C(0x3d980000), UINT32_C(0xbd980000), UINT32_C(0x3de40000), UINT32_C(0xbde40000), UINT32_C(0x3e180000), UINT32_C(0xbe180000),
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x3c980000), UINT32_C(0xbc980000), UINT32_C(0x3d180000), UINT32_C(0xbd180000), UINT32_C(0x3d640000), UINT32_C(0xbd640000),
            UINT32_C(0x3d980000), UINT32_C(0xbd980000), UINT32_C(0x3d980000), UINT32_C(0xbd980000), UINT32_C(0x3de40000), UINT32_C(0xbde40000), UINT32_C(0x3e180000), UINT32_C(0xbe180000),
        },
    },
{
        "q4_ue4m4_fast:ramp", 46, 17,
        {
            UINT32_C(0xbe9eb852), UINT32_C(0xbe947ae1), UINT32_C(0xbe8a3d71), UINT32_C(0xbe800000), UINT32_C(0xbe6b851f), UINT32_C(0xbe570a3d), UINT32_C(0xbe428f5c), UINT32_C(0xbe2e147b),
            UINT32_C(0xbe19999a), UINT32_C(0xbe051eb8), UINT32_C(0xbde147ae), UINT32_C(0xbdb851ec), UINT32_C(0xbd8f5c29), UINT32_C(0xbd4ccccd), UINT32_C(0xbcf5c28f), UINT32_C(0xbc23d70a),
            UINT32_C(0x3c23d70a), UINT32_C(0x3cf5c28f), UINT32_C(0x3d4ccccd), UINT32_C(0x3d8f5c29), UINT32_C(0x3db851ec), UINT32_C(0x3de147ae), UINT32_C(0x3e051eb8), UINT32_C(0x3e19999a),
            UINT32_C(0x3e2e147b), UINT32_C(0x3e428f5c), UINT32_C(0x3e570a3d), UINT32_C(0x3e6b851f), UINT32_C(0x3e800000), UINT32_C(0x3e8a3d71), UINT32_C(0x3e947ae1), UINT32_C(0x3e9eb852),
        },
        { 0x0f, 0x1f, 0x2f, 0x2e, 0x3e, 0x4e, 0x4d, 0x5d, 0x5d, 0x5c, 0x6c, 0x6b, 0x6a, 0x7a, 0x79, 0x70, 0x2e, 0x00 },
        {
            UINT32_C(0xbe960000), UINT32_C(0xbe960000), UINT32_C(0xbe960000), UINT32_C(0xbe700000), UINT32_C(0xbe700000), UINT32_C(0xbe700000), UINT32_C(0xbe340000), UINT32_C(0xbe340000),
            UINT32_C(0xbe340000), UINT32_C(0xbdf00000), UINT32_C(0xbdf00000), UINT32_C(0xbdb40000), UINT32_C(0xbd700000), UINT32_C(0xbd700000), UINT32_C(0xbcf00000), UINT32_C(0x00000000),
            UINT32_C(0x00000000), UINT32_C(0x3cf00000), UINT32_C(0x3d700000), UINT32_C(0x3d700000), UINT32_C(0x3db40000), UINT32_C(0x3df00000), UINT32_C(0x3df00000), UINT32_C(0x3e340000),
            UINT32_C(0x3e340000), UINT32_C(0x3e340000), UINT32_C(0x3e700000), UINT32_C(0x3e700000), UINT32_C(0x3e700000), UINT32_C(0x3e960000), UINT32_C(0x3e960000), UINT32_C(0x3e960000),
        },
    },
{
        "q4_ue4m4_fast:dual_asymmetric", 46, 17,
        {
            UINT32_C(0xbbf5c28f), UINT32_C(0xbbd4fdf4), UINT32_C(0xbbb43958), UINT32_C(0xbb9374bc), UINT32_C(0xbb656042), UINT32_C(0xbb23d70a), UINT32_C(0xbac49ba6), UINT32_C(0xba03126f),
            UINT32_C(0x3a03126f), UINT32_C(0x3ac49ba6), UINT32_C(0x3b23d70a), UINT32_C(0x3b656042), UINT32_C(0x3b9374bc), UINT32_C(0x3bb43958), UINT32_C(0x3bd4fdf4), UINT32_C(0x3bf5c28f),
            UINT32_C(0xbf533333), UINT32_C(0xbf370a3d), UINT32_C(0xbf1ae148), UINT32_C(0xbefd70a4), UINT32_C(0xbec51eb8), UINT32_C(0xbe8ccccd), UINT32_C(0xbe28f5c3), UINT32_C(0xbd6147ae),
            UINT32_C(0x3d6147ae), UINT32_C(0x3e28f5c3), UINT32_C(0x3e8ccccd), UINT32_C(0x3ec51eb8), UINT32_C(0x3efd70a4), UINT32_C(0x3f1ae148), UINT32_C(0x3f370a3d), UINT32_C(0x3f533333),
        },
        { 0xf0, 0xe0, 0xe0, 0xd0, 0xc0, 0xb0, 0xa0, 0x90, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x60, 0x70, 0x45, 0x00 },
        {
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000),
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000),
            UINT32_C(0xbf520000), UINT32_C(0xbf280000), UINT32_C(0xbf280000), UINT32_C(0xbefc0000), UINT32_C(0xbea80000), UINT32_C(0xbe7c0000), UINT32_C(0xbe280000), UINT32_C(0xbda80000),
            UINT32_C(0x3da80000), UINT32_C(0x3e280000), UINT32_C(0x3e7c0000), UINT32_C(0x3ea80000), UINT32_C(0x3efc0000), UINT32_C(0x3f280000), UINT32_C(0x3f280000), UINT32_C(0x3f520000),
        },
    },
{
        "q4_ue4m4_fast:subnormal_and_small", 46, 17,
        {
            UINT32_C(0x000116c2), UINT32_C(0x800116c2), UINT32_C(0x000116c2), UINT32_C(0x800116c2), UINT32_C(0x000116c2), UINT32_C(0x800116c2), UINT32_C(0x000116c2), UINT32_C(0x800116c2),
            UINT32_C(0x3ad1b717), UINT32_C(0xbaebedfa), UINT32_C(0x3b03126f), UINT32_C(0xbb102de0), UINT32_C(0x3b1d4952), UINT32_C(0xbb2a64c3), UINT32_C(0x3b378034), UINT32_C(0xbb449ba6),
            UINT32_C(0x3b51b717), UINT32_C(0xbb5ed289), UINT32_C(0x3b6bedfa), UINT32_C(0xbb79096c), UINT32_C(0x3b83126f), UINT32_C(0xbb89a027), UINT32_C(0x3b902de0), UINT32_C(0xbb96bb99),
            UINT32_C(0x3b9d4952), UINT32_C(0xbba3d70a), UINT32_C(0x3baa64c3), UINT32_C(0xbbb0f27c), UINT32_C(0x3bb78034), UINT32_C(0xbbbe0ded), UINT32_C(0x3bc49ba6), UINT32_C(0xbbcb295f),
        },
        { 0x20, 0xa0, 0x20, 0xb0, 0x30, 0xb0, 0x30, 0xb0, 0x31, 0xb9, 0x41, 0xca, 0x42, 0xca, 0x42, 0xca, 0x03, 0x00 },
        {
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000),
            UINT32_C(0x3ac00000), UINT32_C(0xbac00000), UINT32_C(0x3ac00000), UINT32_C(0xbb400000), UINT32_C(0x3b400000), UINT32_C(0xbb400000), UINT32_C(0x3b400000), UINT32_C(0xbb400000),
            UINT32_C(0x3b400000), UINT32_C(0xbb400000), UINT32_C(0x3b400000), UINT32_C(0xbb900000), UINT32_C(0x3b900000), UINT32_C(0xbb900000), UINT32_C(0x3b900000), UINT32_C(0xbb900000),
            UINT32_C(0x3b900000), UINT32_C(0xbb900000), UINT32_C(0x3bc00000), UINT32_C(0xbbc00000), UINT32_C(0x3bc00000), UINT32_C(0xbbc00000), UINT32_C(0x3bc00000), UINT32_C(0xbbc00000),
        },
    },
{
        "q4_ue4m4_fast:random_normal", 46, 17,
        {
            UINT32_C(0x3c1aec2d), UINT32_C(0x3e436e89), UINT32_C(0xbcc41e88), UINT32_C(0xbc47d629), UINT32_C(0x3e979e2c), UINT32_C(0x3e61f1bd), UINT32_C(0x3d0fdba8), UINT32_C(0x3d3cb232),
            UINT32_C(0xbdc000d6), UINT32_C(0xbe0f2c2c), UINT32_C(0xbde99777), UINT32_C(0xbd69fe91), UINT32_C(0x3cfaf84d), UINT32_C(0xbc867f72), UINT32_C(0xbdf4d8af), UINT32_C(0x3db8368d),
            UINT32_C(0x3e670dbe), UINT32_C(0xbd21f00e), UINT32_C(0x3df4f6cf), UINT32_C(0x3db3e691), UINT32_C(0x3e60bb7b), UINT32_C(0xbd08d627), UINT32_C(0x3dc0a073), UINT32_C(0x3e2475af),
            UINT32_C(0xbce9b2d8), UINT32_C(0x3dcfe8b4), UINT32_C(0x3dc274ad), UINT32_C(0x3e4e639e), UINT32_C(0x3e886760), UINT32_C(0x3c970550), UINT32_C(0x3aa4030a), UINT32_C(0xbd3a8f78),
        },
        { 0x60, 0x95, 0x49, 0x30, 0x67, 0x96, 0x31, 0x52, 0x9b, 0x4c, 0x3c, 0x6a, 0x71, 0x19, 0x0c, 0xa3, 0x2d, 0x00 },
        {
            UINT32_C(0x00000000), UINT32_C(0x3e2e0000), UINT32_C(0xbce80000), UINT32_C(0x00000000), UINT32_C(0x3e910000), UINT32_C(0x3e680000), UINT32_C(0x3ce80000), UINT32_C(0x3d680000),
            UINT32_C(0xbdae0000), UINT32_C(0xbde80000), UINT32_C(0xbde80000), UINT32_C(0xbd680000), UINT32_C(0x3ce80000), UINT32_C(0xbce80000), UINT32_C(0xbde80000), UINT32_C(0x3dae0000),
            UINT32_C(0x3e680000), UINT32_C(0xbce80000), UINT32_C(0x3de80000), UINT32_C(0x3dae0000), UINT32_C(0x3e680000), UINT32_C(0xbce80000), UINT32_C(0x3dae0000), UINT32_C(0x3e2e0000),
            UINT32_C(0xbce80000), UINT32_C(0x3de80000), UINT32_C(0x3dae0000), UINT32_C(0x3e680000), UINT32_C(0x3e910000), UINT32_C(0x3ce80000), UINT32_C(0x00000000), UINT32_C(0xbd680000),
        },
    },
{
        "q4_ue4m4_fast:random_uniform", 46, 17,
        {
            UINT32_C(0x3fa9b38a), UINT32_C(0x3c58c48c), UINT32_C(0xbfab9480), UINT32_C(0xbc672abe), UINT32_C(0xbfaa3389), UINT32_C(0x3eae653c), UINT32_C(0x3f2fb179), UINT32_C(0x3fb31651),
            UINT32_C(0x3f46999d), UINT32_C(0xbfc7b598), UINT32_C(0x3f23855e), UINT32_C(0xbf02af14), UINT32_C(0xbf8e025e), UINT32_C(0x3e1db17b), UINT32_C(0x3f412170), UINT32_C(0x3cbc3ed2),
            UINT32_C(0x3ece0ac6), UINT32_C(0x3fc3f41c), UINT32_C(0xbfa06f7c), UINT32_C(0xbf9389a2), UINT32_C(0x3f201259), UINT32_C(0xbf854a1f), UINT32_C(0x3fd9319a), UINT32_C(0x3f99a462),
            UINT32_C(0xbf275f5b), UINT32_C(0xbe8ad355), UINT32_C(0x3ec697ad), UINT32_C(0xbed45fd0), UINT32_C(0xbfa1ee0b), UINT32_C(0x3f5e4cfc), UINT32_C(0x3f41fcbb), UINT32_C(0xbd12d00d),
        },
        { 0x26, 0x70, 0xee, 0xe0, 0x4e, 0xd2, 0x74, 0x66, 0xc4, 0xaf, 0x24, 0xbb, 0xed, 0x51, 0x44, 0x00, 0x55, 0x00 },
        {
            UINT32_C(0x3fa80000), UINT32_C(0x00000000), UINT32_C(0xbfa80000), UINT32_C(0x00000000), UINT32_C(0xbfa80000), UINT32_C(0x3ea80000), UINT32_C(0x3f280000), UINT32_C(0x3fa80000),
            UINT32_C(0x3f280000), UINT32_C(0xbfd20000), UINT32_C(0x3f280000), UINT32_C(0xbefc0000), UINT32_C(0xbf7c0000), UINT32_C(0x3e280000), UINT32_C(0x3f280000), UINT32_C(0x00000000),
            UINT32_C(0x3ea80000), UINT32_C(0x3fd20000), UINT32_C(0xbfa80000), UINT32_C(0xbfa80000), UINT32_C(0x3f280000), UINT32_C(0xbf7c0000), UINT32_C(0x3fd20000), UINT32_C(0x3fa80000),
            UINT32_C(0xbf280000), UINT32_C(0xbea80000), UINT32_C(0x3ea80000), UINT32_C(0xbefc0000), UINT32_C(0xbfa80000), UINT32_C(0x3f7c0000), UINT32_C(0x3f280000), UINT32_C(0x00000000),
        },
    },
{
        "q4_ue4m4_fast:dynamic_range", 46, 17,
        {
            UINT32_C(0x3a800000), UINT32_C(0xbb000000), UINT32_C(0x3b800000), UINT32_C(0xbc000000), UINT32_C(0x3c800000), UINT32_C(0xbd000000), UINT32_C(0x3d800000), UINT32_C(0xbe000000),
            UINT32_C(0x3e800000), UINT32_C(0xbf000000), UINT32_C(0x3f800000), UINT32_C(0xc0000000), UINT32_C(0x3a800000), UINT32_C(0xbb000000), UINT32_C(0x3b800000), UINT32_C(0xbc000000),
            UINT32_C(0x3c800000), UINT32_C(0xbd000000), UINT32_C(0x3d800000), UINT32_C(0xbe000000), UINT32_C(0x3e800000), UINT32_C(0xbf000000), UINT32_C(0x3f800000), UINT32_C(0xc0000000),
            UINT32_C(0x3a800000), UINT32_C(0xbb000000), UINT32_C(0x3b800000), UINT32_C(0xbc000000), UINT32_C(0x3c800000), UINT32_C(0xbd000000), UINT32_C(0x3d800000), UINT32_C(0xbe000000),
        },
        { 0x00, 0x00, 0x00, 0x00, 0x10, 0xa0, 0x40, 0xe0, 0x01, 0x0a, 0x04, 0x0e, 0x00, 0x00, 0x00, 0x00, 0x60, 0x00 },
        {
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000),
            UINT32_C(0x3e800000), UINT32_C(0xbf000000), UINT32_C(0x3f800000), UINT32_C(0xc0000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000),
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x3e800000), UINT32_C(0xbf000000), UINT32_C(0x3f800000), UINT32_C(0xc0000000),
            UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000), UINT32_C(0x00000000),
        },
    }
};

static uint32_t float_bits(float value) {
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static bool test_identity_and_metadata() {
    if (GGML_TYPE_Q4_0_ROCMFP4_UE4M4_FAST != 108 || GGML_TYPE_COUNT != 109) return false;
    if (ggml_blck_size(GGML_TYPE_Q4_0_ROCMFP4_UE4M4_FAST) != 32) return false;
    if (ggml_type_size(GGML_TYPE_Q4_0_ROCMFP4_UE4M4_FAST) != 17) return false;
    if (ggml_row_size(GGML_TYPE_Q4_0_ROCMFP4_UE4M4_FAST, 32) != 17) return false;
    if (rocmfp4_validate_row_data_ue4m4_fast(nullptr, 16)) return false;
    if (!rocmfp4_validate_row_data_ue4m4_fast(nullptr, 17)) return false;

    for (int metadata = 0; metadata < 256; ++metadata) {
        block_rocmfp4_ue4m4_fast block = {};
        block.qs[0] = 0x11;
        block.e = (uint8_t) metadata;
        float output[32] = {};
        rocmfp4_dequantize_row_q4_0_ue4m4_fast(&block, output, 32);
        const int exponent = metadata >> 4;
        const int mantissa = metadata & 15;
        const float expected = exponent == 0 ? std::ldexp((float) mantissa, -11) : std::ldexp((float) (16 + mantissa), exponent - 12);
        if (float_bits(output[0]) != float_bits(expected) || float_bits(output[16]) != float_bits(expected)) return false;
    }
    return true;
}

static bool test_sealed_f1_oracle() {
    for (const auto & item : oracle_cases) {
        float input[32];
        float output[32];
        block_rocmfp4_ue4m4_fast block = {};
        std::memcpy(input, item.input_bits, sizeof(input));
        rocmfp4_quantize_row_q4_0_ue4m4_fast_ref(input, &block, 32);
        if (item.type_id != 46 || item.block_bytes != sizeof(block) || std::memcmp(&block, item.wire, sizeof(block)) != 0) {
            std::fprintf(stderr, "wire mismatch: %s\n", item.name);
            return false;
        }
        rocmfp4_dequantize_row_q4_0_ue4m4_fast(&block, output, 32);
        if (std::memcmp(output, item.output_bits, sizeof(output)) != 0) {
            std::fprintf(stderr, "dequant mismatch: %s\n", item.name);
            return false;
        }
    }
    return true;
}

static bool test_recipe_policy() {
    const llama_quant_model_desc desc = {
        "qwen35", 5120, 17408, 65, 24, 4, 0, 256, 256,
    };
    llama_model * model = llama_quant_model_from_metadata(&desc);
    if (!model) {
        return false;
    }

    llama_model_quantize_params params = llama_model_quantize_default_params();
    quantize_state_impl * qs = llama_quant_init(model, &params);
    if (!qs) {
        llama_model_free(model);
        return false;
    }

    ggml_init_params ctx_params = { 6*ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ctx_params);
    if (!ctx) {
        llama_quant_free(qs);
        llama_model_free(model);
        return false;
    }

    std::vector<ggml_tensor *> tensors;
    auto add = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1);
        ggml_set_name(tensor, name);
        tensors.push_back(tensor);
    };
    add("output.weight",                    5120, 248320);
    add("token_embd.weight",                5120, 248320);
    add("blk.3.attn_k.weight",              5120,   1024);
    add("blk.3.attn_v.weight",              5120,   1024);
    add("blk.3.ffn_down.weight",           17408,   5120);
    add("blk.64.nextn.eh_proj.weight",     10240,   5120);

    bool ok = true;
    for (ggml_tensor * tensor : tensors) {
        ok = ok && llama_quant_tensor_allows_quantization(qs, tensor);
    }

    auto check = [&](llama_ftype ftype, ggml_type embedding_type) {
        std::vector<ggml_type> types(tensors.size(), GGML_TYPE_COUNT);
        llama_quant_compute_types(qs, ftype, tensors.data(), types.data(), tensors.size());
        return types[0] == GGML_TYPE_Q4_0_ROCMFP4_UE4M4_FAST &&
               types[1] == embedding_type &&
               types[2] == GGML_TYPE_Q4_0_ROCMFP4_UE4M4_FAST &&
               types[3] == GGML_TYPE_Q4_0_ROCMFP4_UE4M4_FAST &&
               types[4] == GGML_TYPE_Q4_0_ROCMFP4_UE4M4_FAST &&
               types[5] == GGML_TYPE_Q8_0;
    };

    ok = ok && llama_ftype_get_default_type(LLAMA_FTYPE_MOSTLY_Q4_0_ROCMFP4_UE4M4_FAST) == GGML_TYPE_Q4_0_ROCMFP4_UE4M4_FAST;
    ok = ok && check(LLAMA_FTYPE_MOSTLY_Q4_0_ROCMFP4_UE4M4_STRIX,      GGML_TYPE_Q6_K);
    ok = ok && check(LLAMA_FTYPE_MOSTLY_Q4_0_ROCMFP4_UE4M4_STRIX_LEAN, GGML_TYPE_Q5_K);

    ggml_free(ctx);
    llama_quant_free(qs);
    llama_model_free(model);
    return ok;
}

int main() {
    if (!test_identity_and_metadata()) {
        std::fprintf(stderr, "FAIL identity/metadata\n");
        return 1;
    }
    if (!test_sealed_f1_oracle()) {
        return 2;
    }
    if (!test_recipe_policy()) {
        std::fprintf(stderr, "FAIL recipe policy\n");
        return 3;
    }
    std::printf("PASS UE4M4 FAST: identity=108 metadata=256 oracle=%zu recipes=2\n", sizeof(oracle_cases)/sizeof(oracle_cases[0]));
    return sizeof(oracle_cases)/sizeof(oracle_cases[0]) == 10 ? 0 : 4;
}
