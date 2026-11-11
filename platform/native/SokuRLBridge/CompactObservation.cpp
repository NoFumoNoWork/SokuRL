#include "CompactObservation.hpp"
#include "CombatCapture.hpp"
#include <BattleManager.hpp>
#include <Windows.h>
#include <algorithm>
#include <cstring>
#include <cwchar>
#include <intrin.h>
#include <cmath>

namespace SokuRLBridge {
namespace {
HANDLE handle = nullptr;
CompactHeader *mapping = nullptr;
bool valid = false;
struct Motion { double x, y; unsigned action, age, serial; };
struct MotionEntry { unsigned address; Motion motion; };
MotionEntry previous[2][2048]{}, following[2][2048]{};
MotionEntry *motionEntry(MotionEntry (&table)[2048], unsigned address, bool create) {
    for (unsigned i = 0, key = (address >> 4) & 2047; i < 2048; ++i) {
        auto &entry = table[(key + i) & 2047];
        if (entry.address == address) return &entry;
        if (!entry.address) {
            if (create) { entry.address = address; return &entry; }
            return nullptr;
        }
    }
    return nullptr;
}
std::uint64_t previousFrame = UINT64_MAX;
unsigned previousSegment = UINT32_MAX;
template<class T> T value(std::uintptr_t address);

void dangerMap(const RawFrameState &state) {
    if (state.frameId % 4 != 0) return;
    if (mapping->mapFrame == state.frameId && previousSegment == state.segmentId) return;
    if (previousSegment != state.segmentId || previousFrame == UINT64_MAX || state.frameId <= previousFrame) {
        std::memset(previous, 0, sizeof(previous)); previousFrame = UINT64_MAX;
    }
    std::memset(mapping->danger, 0, sizeof(mapping->danger));
    const double dt = previousFrame == UINT64_MAX ? 0. : double(state.frameId - previousFrame);
    for (unsigned owner = 0; owner < 2; ++owner) {
        std::memset(following[owner], 0, sizeof(following[owner]));
        const auto &observer = owner ? state.p1 : state.p2;
        auto *maps = mapping->danger[1 - owner];
        for (unsigned i = 0; i < mapping->counts[owner]; ++i) {
            const auto address = mapping->addresses[owner][i];
            const auto &object = *reinterpret_cast<const SokuLib::ObjectManager *>(address);
            const auto serial = combatObjectSerial(reinterpret_cast<void *>(address));
            Motion now{object.position.x, object.position.y, unsigned(object.action), object.frameCount, serial};
            const auto *old = motionEntry(previous[owner], address, false);
            const bool known = dt > 0 && old &&
                old->motion.action == now.action && now.age >= old->motion.age &&
                serial != 0 && serial == old->motion.serial;
            const double vx = known ? (now.x - old->motion.x) / dt * observer.facing : 0.;
            const double vy = known ? (now.y - old->motion.y) / dt : 0.;
            auto *next = motionEntry(following[owner], address, true);
            if (!next) { mapping->result = -1; return; }
            next->motion = now;
            for (unsigned box = 0; box < object.hitBoxCount; ++box) {
                // attackarea uses +0x1CB (SokuLib hitBoxCount); retain the
                // existing reader's relative-box transform and truncation order.
                const auto pointer = value<unsigned>(address + 0x320 + box * 4);
                const auto at = pointer ? pointer : address + 0x220 + box * 16;
                int coordinates[4]; std::memcpy(coordinates, reinterpret_cast<void *>(at), 16);
                if (pointer) {
                    coordinates[0] = int(coordinates[0] + object.position.x);
                    coordinates[2] = int(coordinates[2] + object.position.x);
                    coordinates[1] = int(coordinates[1] - object.position.y);
                    coordinates[3] = int(coordinates[3] - object.position.y);
                }
                const double xa = coordinates[0] - observer.x, xb = coordinates[2] - observer.x;
                const double ya = -double(coordinates[1]) - observer.y, yb = -double(coordinates[3]) - observer.y;
                double x0 = std::min(xa, xb), x1 = std::max(xa, xb);
                const double y0 = std::min(ya, yb), y1 = std::max(ya, yb);
                if (observer.facing == -1) { const double t = x0; x0 = -x1; x1 = -t; }
                for (unsigned c = 0; c < 3; ++c) {
                    const double t = c * 4., last = c ? (c - 1) * 4. : 0.;
                    const double left = std::min(x0 + vx * t, x0 + vx * last);
                    const double right = std::max(x1 + vx * t, x1 + vx * last);
                    const double bottom = std::min(y0 + vy * t, y0 + vy * last);
                    const double top = std::max(y1 + vy * t, y1 + vy * last);
                    for (unsigned row = 0; row < 16; ++row) for (unsigned col = 0; col < 24; ++col) {
                        const double cellLeft = -640. + col * (1280. / 24.);
                        const double cellBottom = -240. + row * 60.;
                        const double dx = std::max({left - (cellLeft + 1280. / 24.), cellLeft - right, 0.});
                        const double dy = std::max({bottom - (cellBottom + 60.), cellBottom - top, 0.});
                        const float risk = float(std::max(0., 1. - std::hypot(dx, dy) / 24.));
                        auto &out = maps[(c * 16 + row) * 24 + col]; out = std::max(out, risk);
                    }
                }
            }
        }
        std::memcpy(previous[owner], following[owner], sizeof(previous[owner]));
    }
    previousFrame = state.frameId; previousSegment = state.segmentId;
    mapping->mapFrame = state.frameId;
}

template<class T> T value(std::uintptr_t address) {
    T result;
    std::memcpy(&result, reinterpret_cast<const void *>(address), sizeof(T));
    return result;
}

// Only fields already consumed by native_reader.py are copied. This is not a
// process-memory dump: absent ranges remain absent and the decoder traps on them.
void region(std::uintptr_t address, unsigned size) {
    if (!valid || !address || mapping->payloadBytes + size + 8 > COMPACT_DATA_BYTES) {
        valid = false;
        return;
    }
    auto *out = mapping->data + mapping->payloadBytes;
    const auto pointer = static_cast<std::uint32_t>(address);
    std::memcpy(out, &pointer, 4);
    std::memcpy(out + 4, &size, 4);
    std::memcpy(out + 8, reinterpret_cast<const void *>(address), size);
    mapping->payloadBytes += size + 8;
    ++mapping->regionCount;
}

void entity(std::uintptr_t address) {
    region(address + 0xEC, 16);
    region(address + 0x104, 1);
    region(address + 0x13C, 4);
    region(address + 0x144, 4);
    region(address + 0x184, 2);
    region(address + 0x196, 2);
    const auto animation = value<std::uint32_t>(address + 0x150);
    region(address + 0x150, 4);
    if (!animation) { valid = false; return; }
    region(animation + 0xA, 4);
    region(animation + 0x4C, 8);
    region(address + 0x1CB, 2);
    for (unsigned kind = 0; kind < 2; ++kind) {
        const auto count = value<unsigned char>(address + (kind ? 0x1CB : 0x1CC));
        if (count > 16) { valid = false; return; }
        for (unsigned i = 0; i < count; ++i) {
            std::uint32_t pointer = 0;
            if (kind) {
                region(address + 0x320 + i * 4, 4);
                pointer = value<std::uint32_t>(address + 0x320 + i * 4);
            } else {
                region(address + 0x334 + i * 4, 4);
            }
            region(pointer ? pointer : address + (kind ? 0x220 : 0x1D0) + i * 16, 16);
        }
    }
}

void fighter(std::uintptr_t address, unsigned character) {
    entity(address);
    const unsigned shorts[] = {0x49E, 0x4A0, 0x4A2, 0x4A8, 0x4B4, 0x4B6, 0x4B8,
        0x5E4, 0x528, 0x526, 0x834, 0x560, 0x850, 0x852, 0x84E};
    for (auto offset : shorts) region(address + offset, 2);
    const unsigned floats[] = {0x4B0, 0x4D0, 0x530, 0x534, 0x844, 0x840};
    for (auto offset : floats) region(address + offset, 4);
    for (auto offset : {0x49B, 0x4AD, 0x573, 0x5E6}) region(address + offset, 1);
    region(address + 0x6C4, 16);
    if (character == 0) { region(address + 0x8B4, 2); region(address + 0x8B6, 2); }
    else if (character == 1) region(address + 0x892, 2);
    else { valid = false; return; }
    // Deck order is deliberately not captured. Hand semantics stay in the
    // existing reader, including persistent null-card entries.
    region(address + 0x5EC, 16);
    const auto table = value<std::uint32_t>(address + 0x5EC);
    const auto maximum = value<std::uint32_t>(address + 0x5F0);
    const auto point = value<std::int32_t>(address + 0x5F4);
    const auto count = value<std::int32_t>(address + 0x5F8);
    // The existing reader traverses display slots using the gauge-derived
    // count. The actual hand count separately controls the selected-card read.
    const auto visible = std::min(5, int(value<std::uint16_t>(address + 0x5E4) / 500)
        + int(value<std::uint8_t>(address + 0x5E6)));
    if (count < 0 || count > 5 || (count && !maximum)
        || ((count || (maximum && visible)) && (!table || point < 0))) {
        valid = false; return;
    }
    for (int i = 0; maximum && i < visible; ++i) {
        const auto slot = table + ((point + i) % maximum) * 4;
        region(slot, 4);
        const auto card = value<std::uint32_t>(slot);
        if (card) region(card, 4);
    }
    if (count) {
        const auto slot = table + point * 4;
        region(slot, 4);
        const auto card = value<std::uint32_t>(slot);
        if (card) region(card, 4); else valid = false;
    }
    region(address + 0x750, 4);
    const auto manager = value<std::uint32_t>(address + 0x750);
    if (manager) {
        region(manager, 4);
        const auto keys = value<std::uint32_t>(manager);
        if (keys) region(keys + 0x38, 32); else valid = false;
    } else region(address + 0x754, 32);
}
}

bool initializeCompact(unsigned capacity) {
    if (capacity != 32 && capacity != 48) return false;
    wchar_t name[96];
    swprintf_s(name, L"Local\\SokuRLCompact_%lu", GetCurrentProcessId());
    handle = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
        sizeof(CompactHeader), name);
    if (handle) mapping = static_cast<CompactHeader *>(MapViewOfFile(handle,
        FILE_MAP_ALL_ACCESS, 0, 0, sizeof(CompactHeader)));
    if (!mapping) { closeCompact(); return false; }
    std::memset(mapping, 0, sizeof(*mapping));
    mapping->magic = COMPACT_MAGIC; mapping->version = COMPACT_VERSION;
    mapping->studentCapacity = capacity; mapping->frame = UINT64_MAX;
    mapping->mapFrame = UINT64_MAX;
    return true;
}
bool compactEnabled() { return mapping != nullptr; }
bool compactFullRequested() { return mapping && mapping->requestFull != 0; }
void invalidateCompactGeometry() {
    std::memset(previous, 0, sizeof(previous)); previousFrame = UINT64_MAX;
    if (mapping) mapping->mapFrame = UINT64_MAX;
}

void beginCompact(SokuLib::BattleManager *manager, RawFrameState &state, ObjectCapture capture) {
    if (!mapping) return;
    InterlockedIncrement(&mapping->sequence);
    valid = true; mapping->result = 1;
    mapping->frame = state.frameId; mapping->segment = state.segmentId;
    mapping->regionCount = mapping->payloadBytes = 0;
    const std::uintptr_t world[] = {0x8985D8, 0x8971C0, 0x8971C4, 0x8971CC, 0x8971CE, 0x899D0D};
    for (unsigned i = 0; i < 6; ++i) mapping->world[i] = i < 3 ? value<std::int32_t>(world[i]) :
        i == 3 ? value<std::int16_t>(world[i]) : value<std::int8_t>(world[i]);
    for (unsigned seat = 0; seat < 2; ++seat) {
        const auto &player = seat ? manager->rightCharacterManager : manager->leftCharacterManager;
        const auto address = reinterpret_cast<std::uintptr_t>(&player);
        mapping->players[seat] = static_cast<std::uint32_t>(address);
        const auto character = seat ? state.p2.characterId : state.p1.characterId;
        fighter(address, character);
        const auto &list = player.objects.list;
        unsigned count = 0;
        auto *node = list.head ? list.head->next : nullptr;
        while (node && node != list.head && count < COMPACT_MAX_OBJECTS) {
            if (!node->val) { valid = false; break; }
            mapping->addresses[seat][count] = reinterpret_cast<std::uint32_t>(node->val);
            entity(mapping->addresses[seat][count]);
            if (count < MAX_OBJECTS_PER_PLAYER)
                capture(*node->val, seat, count, seat ? state.p2Objects[count] : state.p1Objects[count]);
            ++count; node = node->next;
        }
        if (count != list.size || (node && node != list.head)) valid = false;
        mapping->counts[seat] = count;
        mapping->overflow[seat] = count > mapping->studentCapacity;
        (seat ? state.p2ObjectCount : state.p1ObjectCount) = std::min(count, MAX_OBJECTS_PER_PLAYER);
        (seat ? state.p2ObjectOverflow : state.p1ObjectOverflow) = count > MAX_OBJECTS_PER_PLAYER;
    }
    if (!valid) mapping->result = -1;
    if (valid) {
        // Observation math must not leak x87/MXCSR status or control changes
        // into the next original simulation update.
        alignas(16) unsigned char floatingState[512];
        _fxsave(floatingState);
        dangerMap(state);
        _fxrstor(floatingState);
    }
}
void finishCompact(const RawFrameState &state, bool hashComputed) {
    if (!mapping) return;
    mapping->hashValid = hashComputed ? 1U : 0U;
    mapping->hash = state.stateHash;
    InterlockedExchange(&mapping->requestFull, 0);
    MemoryBarrier();
    InterlockedIncrement(&mapping->sequence);
}
void closeCompact() {
    if (mapping) UnmapViewOfFile(mapping);
    if (handle) CloseHandle(handle);
    mapping = nullptr; handle = nullptr;
}
}
