#pragma once
#include "ControlBlock.hpp"
#include <cstdint>
namespace SokuLib { struct BattleManager; }
namespace SokuRLBridge {
bool installCombatCapture();
bool combatCaptureEnabled();
bool combatProvenanceEnabled();
bool saveCombatCheckpoint();
bool restoreCombatCheckpoint(std::uint32_t segment);
bool replayInputCaptureEnabled();
struct ReplayInputBoundary { std::uint32_t record, remaining; };
void captureReplayInput(unsigned seat, std::uint64_t bridgeFrame, unsigned segment,
    bool inSimulationUpdate, void *keyManager, ReplayInputBoundary before,
    ReplayInputBoundary after, const LogicalInput &originalInputs);
struct CombatActionToken {
    std::uint32_t previous, reserved;
    std::int32_t inputs[8], buffered[8], released[6];
    std::uint32_t inputScope, command, movement;
};
std::uint32_t combatInputBegin(void *);
void combatInputEnd(void *, std::uint32_t);
struct CombatSpawnToken {
    std::uint32_t root, provenance;
    std::uint32_t creator, creatorSerial, caller, helperReturn;
};
CombatActionToken combatActionBegin(void *);
void combatActionEnd(void *, unsigned, unsigned, unsigned, bool, CombatActionToken);
CombatSpawnToken combatSpawnBegin(void *, void *, void *creator=nullptr,
    std::uint32_t caller=0, std::uint32_t helperReturn=0);
void combatSpawnEnd(void *, void *, void *, CombatSpawnToken);
void combatObjectSequence(void *, unsigned caller, unsigned before, unsigned after);
void beginCombatFrame(SokuLib::BattleManager *, std::uint64_t, std::uint32_t);
void endCombatFrame();
void closeCombatCapture();
std::uint32_t combatObjectSerial(void *object);
}
