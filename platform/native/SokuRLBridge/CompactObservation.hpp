#pragma once
#include "ControlBlock.hpp"
#include <cstdint>

namespace SokuLib { struct BattleManager; struct ObjectManager; }
namespace SokuRLBridge {
constexpr unsigned COMPACT_MAGIC = 0x504D4353, COMPACT_VERSION = 2;
constexpr unsigned COMPACT_MAX_OBJECTS = 1024, COMPACT_DATA_BYTES = 2 * 1024 * 1024;
#pragma pack(push, 4)
struct CompactHeader {
    std::uint32_t magic, version;
    volatile long sequence;
    std::int32_t result;
    std::uint64_t frame;
    std::uint32_t segment, hashValid;
    std::uint64_t hash;
    volatile long requestFull;
    std::uint32_t studentCapacity, overflow[2], counts[2], players[2];
    std::int32_t world[6];
    std::uint32_t regionCount, payloadBytes;
    std::uint64_t mapFrame;
    std::uint32_t addresses[2][COMPACT_MAX_OBJECTS];
    unsigned char data[COMPACT_DATA_BYTES];
    float danger[2][3 * 16 * 24];
};
#pragma pack(pop)
static_assert(offsetof(CompactHeader, addresses) == 112, "compact header ABI");
using ObjectCapture = void (*)(const SokuLib::ObjectManager &, std::uint32_t,
    std::uint32_t, ObjectState &);
bool initializeCompact(unsigned capacity);
bool compactEnabled();
bool compactFullRequested();
void invalidateCompactGeometry();
void beginCompact(SokuLib::BattleManager *, RawFrameState &, ObjectCapture);
void finishCompact(const RawFrameState &, bool hashComputed);
void closeCompact();
}
