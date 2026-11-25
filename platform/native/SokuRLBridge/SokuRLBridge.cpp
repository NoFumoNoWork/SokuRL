#include "ControlBlock.hpp"
#include "ImageCapture.hpp"
#include "NativeTrace.hpp"
#include "AudioMute.hpp"
#include "SceneReset.hpp"
#include "ResetTiming.hpp"
#include "FreshReset.hpp"
#include "CombatCapture.hpp"
#include "InputCounters.hpp"
#include "InputIdentityTrace.hpp"
#include "RealtimeInput.hpp"
#include "CompactObservation.hpp"
#include "ProfileDeck.hpp"

#include <BattleManager.hpp>
#include <BattleMode.hpp>
#include <Character.hpp>
#include <Hash.hpp>
#include <InputManager.hpp>
#include <PracticeSettings.hpp>
#include <Profile.hpp>
#include <Scenes.hpp>
#include <SokuAddresses.hpp>
#include <Tamper.hpp>
#include <UnionCast.hpp>
#include <VTables.hpp>
#include <Weather.hpp>

#include <Windows.h>
#include <algorithm>
#include <cwchar>
#include <cstring>
#include <limits>
#include <vector>

namespace
{
using SetInputsMethod = void (SokuLib::KeymapManager::*)();
using BattleProcessMethod = int (SokuLib::Battle::*)();
using BattleRenderMethod = int (SokuLib::Battle::*)();
using BattleManagerProcessMethod = int (SokuLib::BattleManager::*)();
using SelectProcessMethod = int (SokuLib::Select::*)();
using TitleProcessMethod = int (SokuLib::Title::*)();
using ProfileInitializeMethod = void (__thiscall *)(SokuLib::Profile *, char);
using WaitForSingleObjectFunction = DWORD (WINAPI *)(HANDLE, DWORD);
using ActivateWeatherFunction = void (__stdcall *)(int, char);

static_assert(offsetof(SokuLib::Title, menuInputHandler) == 0x610, "SokuLib Title menu layout differs");
static_assert(offsetof(SokuLib::Select, leftSelectionStage) == 0x22C0, "SokuLib Select layout differs");
constexpr DWORD KEYMAP_SET_INPUTS_HOOK = 0x0040A45D;
constexpr DWORD P1_KEYMAP_MANAGER_PTR = 0x008989A0;
constexpr DWORD P2_KEYMAP_MANAGER_PTR = 0x0089918C;
constexpr DWORD P1_INPUT_MANAGER_PTR = 0x00898680;
constexpr DWORD P2_INPUT_MANAGER_PTR = 0x00898684;
constexpr DWORD P1_INPUT_DEVICE = 0x00898678;
constexpr DWORD INPUT_MANAGER_CLUSTER_DEVICE = 0x0089A2BC;
constexpr DWORD FALLBACK_KEY_MANAGER = 0x008986A8;
constexpr DWORD PROFILE_INITIALIZE = 0x00434BF0;
constexpr DWORD ACTIVATE_WEATHER = 0x00439770;
constexpr std::uint32_t LOCAL_BATTLE_SCENE = 5;
constexpr DWORD RENDER_BRANCH = 0x00407FAE;
constexpr DWORD RENDER_PATH = 0x00407FB4;
constexpr DWORD SKIP_RENDER_PATH = 0x00408048;
constexpr DWORD FRAME_WAIT_CALL_OPERAND = 0x00419689;
constexpr DWORD WAIT_FOR_SINGLE_OBJECT_IAT = 0x008570A0;
constexpr std::uint64_t FNV_OFFSET = 14695981039346656037ULL;
constexpr std::uint64_t FNV_PRIME = 1099511628211ULL;

HANDLE g_fileMapping = nullptr;
HANDLE g_traceFileMapping = nullptr;
SokuRLBridge::TraceMapping *g_traceMapping = nullptr;
SokuRLBridge::BridgeMapping *g_mapping = nullptr;
SokuRLBridge::ControlBlock *g_control = nullptr;
SetInputsMethod g_originalSetInputs = nullptr;
BattleProcessMethod g_originalBattleProcess = nullptr;
BattleRenderMethod g_originalBattleRender = nullptr;
bool g_captureImages = false;
bool g_captureStateOnly = false;
bool g_compactFast = false;
bool g_nativeTracing = false;
bool g_renderPending = true;
BattleManagerProcessMethod g_originalBattleManagerProcess = nullptr;
SelectProcessMethod g_originalSelectProcess = nullptr;
TitleProcessMethod g_originalTitleProcess = nullptr;

std::uint32_t g_lastCommandSeq = 0;
std::uint32_t g_segmentId = 0;
std::uint64_t g_currentFrame = 0;
std::uint32_t g_stepsRemaining = 0;
bool g_paused = false;
bool g_inSimulationUpdate = false;
bool g_reconstructing = false;
bool g_battleActive = false;
// Opt-in local human-play session. Default training/ABI12 behavior is unchanged.
bool g_humanMatch = false;
// Opt-in automated full-match lifecycle; leaves human menus and training defaults unchanged.
bool g_trainingMatch = false;
bool g_humanFinished = false;
std::uint32_t g_humanAiSeat = 0;
std::uint32_t g_humanSelectPulse = 0;
HANDLE g_humanMappingHandle = nullptr;
#pragma pack(push, 4)
struct HumanMatchStatus {
    std::uint32_t magic, version, size, sequence;
    std::uint32_t scene, phase, match, round, leftScore, rightScore, stage, music;
    std::uint64_t frame;
    std::uint32_t cardsDisabled, reserved;
};
#pragma pack(pop)
static_assert(sizeof(HumanMatchStatus) == 64, "Human match status ABI changed");
HumanMatchStatus *g_humanStatus = nullptr;
bool g_checkpointArmed = false;
bool g_checkpointSeedRequested = false;
std::uint32_t g_requestedCheckpointSeed = 0;
bool g_restartRequested = false;
bool g_awaitingRestart = false;
bool g_establishAfterRestart = false;
std::uint64_t g_reconstructionTarget = 0;
std::uint64_t g_replayInputFrame = 0;

SokuRLBridge::LogicalInput g_effectiveInputs[2]{};
SokuLib::KeyInput g_activeInputs[2]{};
SokuLib::KeyInput g_countedInputs[2]{};
bool g_nativeInputCounters=false;
bool g_branchContinuation=false;
bool g_originalReplayRecording = false;
bool g_recordingFrameReady = false;
std::uint32_t g_activeInputMask = 0;
std::uint32_t g_activeInputFrames = 0;
bool g_activeInputEnabled = false;
bool g_neutralPending = false;
bool g_vsBootstrapArmed = false;
bool g_vsBootstrapComplete = false;
bool g_nativeCpu = false;
bool g_episodeResetRequested = false;
bool g_headlessRender = false;
bool g_unlimitedPacing = false;
bool g_idleWait = false;
using ResetProviderFunction = std::uint32_t (__cdecl *)();
HMODULE g_resetProvider = nullptr;
ResetProviderFunction g_resetCapture = nullptr;
ResetProviderFunction g_resetRestore = nullptr;
ResetProviderFunction g_resetRelease = nullptr;
ResetProviderFunction g_resetAudit = nullptr;
bool g_resetCaptured = false;
bool g_resetInvalid = false;
struct StageProfile {
    std::uint64_t frequency, frames, simulation, capture, hash, recording;
};
StageProfile *g_profile = nullptr;
HANDLE g_profileHandle = nullptr;
bool g_profileCapture = false;
std::uint64_t profileClock()
{
    LARGE_INTEGER value;
    QueryPerformanceCounter(&value);
    return static_cast<std::uint64_t>(value.QuadPart);
}
bool g_vsPauseAtStart = false;
bool g_cardsDisabled = false;
bool g_vsSeedRequested = false;
std::uint32_t g_vsSeed = 0;
std::uint32_t g_vsP1Character = 1;
std::uint32_t g_vsP2Character = 0;
std::uint32_t g_vsP1Palette = 0;
std::uint32_t g_vsP2Palette = 0;
std::uint32_t g_vsP1Deck = 0;
std::uint32_t g_vsP2Deck = 0;
std::uint32_t g_vsStage = 0;
std::uint32_t g_vsMusic = 0;
std::uint32_t g_fixedWeather = 0;

struct CheckpointIdentity {
    std::uint32_t leftCharacter;
    std::uint32_t rightCharacter;
    std::uint32_t stage;
    std::uint32_t randomSeed;
    std::uint32_t practiceWeather;
    std::uint32_t dummyState;
    std::uint32_t position;
    std::uint32_t guard;
    std::uint32_t counter;
    std::uint32_t airtech;
};

CheckpointIdentity g_checkpoint{};
std::vector<SokuRLBridge::RawFrameState> g_history;
std::uint64_t g_savedFrame = 1;
SokuRLBridge::LogicalInput g_savedEffectiveInputs[2]{};
SokuLib::KeyInput g_savedActiveInputs[2]{};
SokuLib::KeyInput g_savedCountedInputs[2]{};
std::uint32_t g_savedInputMask = 0;
std::uint32_t g_savedInputFrames = 0;
bool g_savedInputEnabled = false;
bool g_savedNeutralPending = false;
CheckpointIdentity g_savedIdentity{};
std::uint32_t g_savedFixedWeather = 0;

#pragma pack(push, 1)
struct NativeGameObjectLayout {
    std::uint8_t offset_000[0x174];
    std::uint32_t parentA;
    std::uint32_t childrenADebugProxy;
    std::uint32_t childrenAHead;
    std::uint32_t childrenACount;
    std::uint8_t offset_184[0x0C];
    std::int32_t collisionType;
    std::int8_t collisionLimit;
    std::uint8_t offset_195[0x1B7];
    std::int32_t lifetime;
    std::int32_t handleId;
    std::uint32_t tail;
    std::int8_t layer;
    std::uint8_t offset_359[3];
    std::uint32_t customData;
    std::int16_t ignoreOwnerTimestop;
    std::int16_t unknown362;
    std::uint32_t parentPlayer;
    std::uint32_t parentObject;
    std::uint8_t offset_36C[0x2C];
    std::uint32_t parentPlayerB;
    std::uint32_t parentB;
    std::uint32_t childrenBDebugProxy;
    std::uint32_t childrenBHead;
    std::uint32_t childrenBCount;
};
#pragma pack(pop)

static_assert(offsetof(NativeGameObjectLayout, collisionType) == 0x190,
    "GameObject collisionType offset changed");
static_assert(offsetof(NativeGameObjectLayout, collisionLimit) == 0x194,
    "GameObject collisionLimit offset changed");
static_assert(offsetof(NativeGameObjectLayout, lifetime) == 0x34C,
    "GameObject lifetime offset changed");
static_assert(offsetof(NativeGameObjectLayout, customData) == 0x35C,
    "GameObject customData offset changed");
static_assert(offsetof(NativeGameObjectLayout, parentObject) == 0x368,
    "GameObject parentObject offset changed");
static_assert(offsetof(NativeGameObjectLayout, parentB) == 0x39C,
    "GameObject parentB offset changed");
static_assert(sizeof(NativeGameObjectLayout) == 0x3AC,
    "GameObject layout size changed");

std::uint32_t load32(const volatile std::uint32_t *value)
{
    return static_cast<std::uint32_t>(InterlockedCompareExchange(
        reinterpret_cast<volatile LONG *>(const_cast<volatile std::uint32_t *>(value)), 0, 0));
}

void store32(volatile std::uint32_t *target, std::uint32_t value)
{
    InterlockedExchange(reinterpret_cast<volatile LONG *>(target), static_cast<LONG>(value));
}

bool createHumanMapping()
{
    if (!g_humanMatch && !g_trainingMatch) return true;
    wchar_t name[96]{};
    swprintf_s(name, L"Local\\SokuRLHumanMatch_%lu", GetCurrentProcessId());
    g_humanMappingHandle = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr,
        PAGE_READWRITE, 0, sizeof(HumanMatchStatus), name);
    if (!g_humanMappingHandle) return false;
    g_humanStatus = static_cast<HumanMatchStatus *>(MapViewOfFile(
        g_humanMappingHandle, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(HumanMatchStatus)));
    if (!g_humanStatus) return false;
    *g_humanStatus = {};
    g_humanStatus->magic = 0x484D4B53;
    g_humanStatus->version = 1;
    g_humanStatus->size = sizeof(HumanMatchStatus);
    return true;
}

void publishHumanState(std::uint32_t phase, SokuLib::BattleManager *manager = nullptr)
{
    if (!g_humanStatus) return;
    InterlockedIncrement(reinterpret_cast<volatile LONG *>(&g_humanStatus->sequence));
    MemoryBarrier();
    g_humanStatus->scene = static_cast<std::uint32_t>(SokuLib::sceneId);
    g_humanStatus->phase = phase; // 0 selection/menu, 1 loading, 2 owned battle, 3 decided/native postmatch
    g_humanStatus->match = g_segmentId;
    g_humanStatus->frame = g_currentFrame;
    g_humanStatus->stage = SokuLib::gameParams.stageId;
    g_humanStatus->music = SokuLib::gameParams.musicId;
    if (manager) {
        g_humanStatus->round = static_cast<unsigned char>(manager->currentRound);
        g_humanStatus->leftScore = static_cast<unsigned char>(manager->leftCharacterManager.score);
        g_humanStatus->rightScore = static_cast<unsigned char>(manager->rightCharacterManager.score);
    }
    g_humanStatus->cardsDisabled = g_cardsDisabled ? 1U : 0U;
    MemoryBarrier();
    InterlockedIncrement(reinterpret_cast<volatile LONG *>(&g_humanStatus->sequence));
}

void beginStatusWrite()
{
    InterlockedIncrement(reinterpret_cast<volatile LONG *>(&g_control->statusSeq));
    MemoryBarrier();
}

void endStatusWrite()
{
    MemoryBarrier();
    InterlockedIncrement(reinterpret_cast<volatile LONG *>(&g_control->statusSeq));
}

bool isPracticeGameplay()
{
    return *reinterpret_cast<const int *>(SokuLib::ADDR_SCENE_ID) == LOCAL_BATTLE_SCENE &&
        SokuLib::mainMode == SokuLib::BATTLE_MODE_PRACTICE;
}

bool isReplayGameplay()
{
    return *reinterpret_cast<const int *>(SokuLib::ADDR_SCENE_ID) == LOCAL_BATTLE_SCENE &&
        SokuLib::subMode == SokuLib::BATTLE_SUBMODE_REPLAY;
}

bool isLocalVersusGameplay()
{
    return *reinterpret_cast<const int *>(SokuLib::ADDR_SCENE_ID) == LOCAL_BATTLE_SCENE &&
        SokuLib::mainMode == SokuLib::BATTLE_MODE_VSPLAYER;
}

bool isSupportedGameplay()
{
    return isPracticeGameplay() || isLocalVersusGameplay() || isReplayGameplay() ||
        (g_nativeCpu && *reinterpret_cast<const int *>(SokuLib::ADDR_SCENE_ID) == LOCAL_BATTLE_SCENE &&
         SokuLib::mainMode == SokuLib::BATTLE_MODE_VSCOM);
}

SokuRLBridge::LogicalInput toLogicalInput(const SokuLib::KeyInput &input)
{
    return {input.horizontalAxis, input.verticalAxis, input.a, input.b, input.c, input.d,
        input.changeCard, input.spellcard};
}

SokuLib::KeyInput toKeyInput(const SokuRLBridge::LogicalInput &input)
{
    return {input.horizontalAxis, input.verticalAxis, input.a, input.b, input.c, input.d,
        input.changeCard, input.spellcard};
}

void suppressCardInputs(SokuLib::KeyInput &input)
{
    if (!g_cardsDisabled)
        return;
    input.changeCard = 0;
    input.spellcard = 0;
}

bool isBoolean(std::int32_t value)
{
    return value == 0 || value == 1;
}

bool isValidInput(const SokuRLBridge::LogicalInput &input, std::uint32_t duration)
{
    return input.horizontalAxis >= -1 && input.horizontalAxis <= 1 &&
        input.verticalAxis >= -1 && input.verticalAxis <= 1 &&
        isBoolean(input.a) && isBoolean(input.b) && isBoolean(input.c) && isBoolean(input.d) &&
        isBoolean(input.changeCard) && isBoolean(input.spellcard) &&
        duration >= 1 && duration <= SokuRLBridge::MAX_DURATION_FRAMES;
}

void publishResult(SokuRLBridge::ResultCode result)
{
    store32(&g_control->resultCode, static_cast<std::uint32_t>(result));
}

void acknowledge(std::uint32_t sequence)
{
    MemoryBarrier();
    store32(&g_control->ackSeq, sequence);
}

std::uint32_t environmentValue(const wchar_t *name, std::uint32_t fallback)
{
    wchar_t value[16]{};
    const auto length = GetEnvironmentVariableW(name, value, _countof(value));
    if (!length || length >= _countof(value))
        return fallback;
    wchar_t *end = nullptr;
    const auto parsed = wcstoul(value, &end, 10);
    return end && *end == L'\0' ? static_cast<std::uint32_t>(parsed) : fallback;
}

void __declspec(naked) renderBranchDispatch()
{
    __asm {
        // Preserve the original JNE first. The injected JMP does not alter EFLAGS.
        jne originalSkip
        cmp dword ptr ds:[008A0044h], 5
        jne originalRender
        cmp byte ptr [g_humanMatch], 0
        jne originalRender
        cmp byte ptr [g_headlessRender], 0
        jne originalSkip
        cmp byte ptr [g_captureImages], 0
        je originalRender
        cmp byte ptr [g_renderPending], 0
        je originalSkip
    originalRender:
        push 00407FB4h
        ret
    originalSkip:
        push 00408048h
        ret
    }
}

bool installHeadlessRenderHook()
{
    if (!g_headlessRender && !g_captureImages)
        return true;

    auto *branch = reinterpret_cast<unsigned char *>(RENDER_BRANCH);
    if (branch[0] != 0x0F || branch[1] != 0x85)
        return false;
    std::int32_t originalDisplacement = 0;
    std::memcpy(&originalDisplacement, branch + 2, sizeof(originalDisplacement));
    if (RENDER_BRANCH + 6 + originalDisplacement != SKIP_RENDER_PATH)
        return false;

    const auto displacement = static_cast<std::int32_t>(
        reinterpret_cast<std::uintptr_t>(renderBranchDispatch) - (RENDER_BRANCH + 5));
    branch[0] = 0xE9;
    std::memcpy(branch + 1, &displacement, sizeof(displacement));
    branch[5] = 0x90;
    return true;
}

DWORD WINAPI framePacingWait(HANDLE object, DWORD timeout)
{
    if (g_unlimitedPacing &&
        *reinterpret_cast<const int *>(SokuLib::ADDR_SCENE_ID) == LOCAL_BATTLE_SCENE &&
        (SokuLib::mainMode == SokuLib::BATTLE_MODE_VSPLAYER ||
         (g_nativeCpu && SokuLib::mainMode == SokuLib::BATTLE_MODE_VSCOM)))
    {
        timeout = 0;
        if (g_idleWait && g_control && g_paused && !g_stepsRemaining &&
            !g_restartRequested && !g_awaitingRestart &&
            load32(&g_control->commandSeq) == g_lastCommandSeq)
            Sleep(1);
    }
    return WaitForSingleObject(object, timeout);
}

WaitForSingleObjectFunction g_framePacingWait = framePacingWait;

bool installUnlimitedPacingHook()
{
    if (!g_unlimitedPacing)
        return true;
    auto *operand = reinterpret_cast<DWORD *>(FRAME_WAIT_CALL_OPERAND);
    if (*operand != WAIT_FOR_SINGLE_OBJECT_IAT)
        return false;
    *operand = reinterpret_cast<DWORD>(&g_framePacingWait);
    return true;
}

void configureVsPlayer(SokuLib::PlayerInfo &info, bool right, std::uint32_t character,
    std::uint32_t palette, std::uint32_t deck)
{
    const auto initializeProfile = reinterpret_cast<ProfileInitializeMethod>(PROFILE_INITIALIZE);
    info.character = static_cast<SokuLib::Character>(character);
    info.isRight = right;
    info.palette = static_cast<unsigned char>(palette);
    info.deck = static_cast<unsigned char>(deck);
    info.effectiveDeck.clear();

    if (right) {
        *reinterpret_cast<SokuLib::KeyManager **>(P2_INPUT_MANAGER_PTR) =
            reinterpret_cast<SokuLib::KeyManager *>(FALLBACK_KEY_MANAGER);
        initializeProfile(&SokuLib::profile2, -1);
        info.keyManager = reinterpret_cast<SokuLib::KeyManager **>(P2_KEYMAP_MANAGER_PTR);
        auto &source = SokuRLBridge::profileDeck(SokuLib::profile2, character, deck);
        for (int i = 0; i < source.size; ++i)
            info.effectiveDeck.push_back(source[i]);
        return;
    }

    *reinterpret_cast<signed char *>(P1_INPUT_DEVICE) = -1;
    *reinterpret_cast<SokuLib::KeyManager **>(P1_INPUT_MANAGER_PTR) =
        reinterpret_cast<SokuLib::KeyManager *>(FALLBACK_KEY_MANAGER);
    initializeProfile(&SokuLib::profile1, -1);
    info.keyManager = reinterpret_cast<SokuLib::KeyManager **>(P1_KEYMAP_MANAGER_PTR);
    auto &source = SokuRLBridge::profileDeck(SokuLib::profile1, character, deck);
    for (int i = 0; i < source.size; ++i)
        info.effectiveDeck.push_back(source[i]);
}

CheckpointIdentity readIdentity()
{
    CheckpointIdentity identity{};
    identity.leftCharacter = static_cast<std::uint32_t>(SokuLib::gameParams.leftPlayerInfo.character);
    identity.rightCharacter = static_cast<std::uint32_t>(SokuLib::gameParams.rightPlayerInfo.character);
    identity.stage = SokuLib::gameParams.stageId;
    identity.randomSeed = SokuLib::gameParams.randomSeed;
    if (SokuLib::practiceSettings) {
        identity.practiceWeather = static_cast<std::uint32_t>(SokuLib::practiceSettings->weather);
        identity.dummyState = static_cast<std::uint32_t>(SokuLib::practiceSettings->state);
        identity.position = SokuLib::practiceSettings->position;
        identity.guard = static_cast<std::uint32_t>(SokuLib::practiceSettings->guard);
        identity.counter = static_cast<std::uint32_t>(SokuLib::practiceSettings->counter);
        identity.airtech = static_cast<std::uint32_t>(SokuLib::practiceSettings->airtech);
    }
    return identity;
}

bool identityMatchesCheckpoint()
{
    const auto current = readIdentity();
    return std::memcmp(&current, &g_checkpoint, sizeof(current)) == 0;
}

void setCheckpointValid(bool valid)
{
    store32(&g_control->checkpointValid, valid ? 1U : 0U);
}

void invalidateCheckpoint(SokuRLBridge::ResultCode reason)
{
    if (!load32(&g_control->checkpointValid))
        return;
    setCheckpointValid(false);
    g_history.clear();
    publishResult(reason);
}

std::uint64_t hashBytes(std::uint64_t hash, const void *data, std::size_t size)
{
    const auto *bytes = static_cast<const unsigned char *>(data);
    for (std::size_t i = 0; i < size; ++i) {
        hash ^= bytes[i];
        hash *= FNV_PRIME;
    }
    return hash;
}

std::uint64_t stateHash(const SokuRLBridge::RawFrameState &state)
{
    std::uint64_t hash = FNV_OFFSET;
    hash = hashBytes(hash, &state.frameId, sizeof(state.frameId));
    hash = hashBytes(hash, &state.sceneId, sizeof(state.sceneId));
    hash = hashBytes(hash, &state.battleMode, sizeof(state.battleMode));
    hash = hashBytes(hash, &state.battleSubMode, sizeof(state.battleSubMode));
    hash = hashBytes(hash, &state.stageId, sizeof(state.stageId));
    hash = hashBytes(hash, &state.roundId, sizeof(state.roundId));
    hash = hashBytes(hash, &state.timeElapsedRaw, sizeof(state.timeElapsedRaw));
    hash = hashBytes(hash, &state.activeWeather, sizeof(state.activeWeather));
    hash = hashBytes(hash, &state.displayedWeather, sizeof(state.displayedWeather));
    hash = hashBytes(hash, &state.weatherCounter, sizeof(state.weatherCounter));
    hash = hashBytes(hash, &state.randomSeed, sizeof(state.randomSeed));
    hash = hashBytes(hash, &state.p1, sizeof(state.p1));
    hash = hashBytes(hash, &state.p2, sizeof(state.p2));
    hash = hashBytes(hash, &state.p1ObjectCount, sizeof(state.p1ObjectCount));
    hash = hashBytes(hash, &state.p2ObjectCount, sizeof(state.p2ObjectCount));
    hash = hashBytes(hash, &state.p1ObjectOverflow, sizeof(state.p1ObjectOverflow));
    hash = hashBytes(hash, &state.p2ObjectOverflow, sizeof(state.p2ObjectOverflow));
    hash = hashBytes(hash, state.p1Objects, sizeof(state.p1Objects));
    return hashBytes(hash, state.p2Objects, sizeof(state.p2Objects));
}

void captureObject(const SokuLib::ObjectManager &object, std::uint32_t owner,
    std::uint32_t index, SokuRLBridge::ObjectState &state)
{
    const auto &projectile = reinterpret_cast<const SokuLib::ProjectileManager &>(object);
    const auto &native = reinterpret_cast<const NativeGameObjectLayout &>(object);
    state.ownerIndex = owner;
    state.listIndex = index;
    state.typeId = reinterpret_cast<std::uint32_t>(object.vtable);
    state.actionId = static_cast<std::uint32_t>(object.action);
    state.actionBlockId = object.actionBlockId;
    state.animationCounter = object.animationCounter;
    state.animationSubFrame = object.animationSubFrame;
    state.frameCount = object.frameCount;
    state.x = object.position.x;
    state.y = object.position.y;
    state.speedX = object.speed.x;
    state.speedY = object.speed.y;
    // Several projectile classes leave this inherited slot uninitialized.
    // Position and speed are stable; expose a canonical value instead of heap noise.
    state.gravity = 0.0f;
    state.direction = object.direction;
    state.hp = object.hp;
    state.hitstop = object.hitstop;
    state.hitBoxCount = object.hitBoxCount;
    state.hurtBoxCount = object.hurtBoxCount;
    state.collisionType = native.collisionType;
    state.collisionLimit = native.collisionLimit;
    state.lifetime = native.lifetime;
    state.characterIndex = projectile.characterIndex;
    state.isActive = projectile.isActive;
}

void captureObjects(const SokuLib::CharacterManager &manager, std::uint32_t owner,
    SokuRLBridge::ObjectState (&states)[SokuRLBridge::MAX_OBJECTS_PER_PLAYER],
    std::uint32_t &count, std::uint32_t &overflow)
{
    const auto &list = manager.objects.list;
    overflow = list.size > SokuRLBridge::MAX_OBJECTS_PER_PLAYER ? 1U : 0U;
    if (!list.head || !list.size)
        return;

    auto *node = list.head->next;
    while (node && node != list.head && count < SokuRLBridge::MAX_OBJECTS_PER_PLAYER) {
        if (node->val)
            captureObject(*node->val, owner, count, states[count]);
        else
            overflow = 1;
        ++count;
        node = node->next;
    }
    if (count < std::min<std::uint32_t>(list.size, SokuRLBridge::MAX_OBJECTS_PER_PLAYER))
        overflow = 1;
}

void captureHand(const SokuLib::CharacterManager &manager, SokuRLBridge::PlayerState &state)
{
    std::fill(std::begin(state.handIds), std::end(state.handIds), -1);
    std::fill(std::begin(state.handCosts), std::end(state.handCosts), -1);
    state.selectedCardIndex = manager.hand.selectedCard;
    const auto count = std::min<unsigned>(manager.cardCount, 5U);
    if (!manager.hand.handCardBase || manager.hand.handCardMax <= 0)
        return;
    for (unsigned i = 0; i < count; ++i) {
        const auto index = (manager.hand.selectedCard + static_cast<int>(i)) % manager.hand.handCardMax;
        const auto *card = manager.hand.handCardBase[index < 0 ? index + manager.hand.handCardMax : index];
        if (card) {
            state.handIds[i] = card->id;
            state.handCosts[i] = card->cost;
        }
    }
}

void capturePlayer(const SokuLib::CharacterManager &manager, const SokuRLBridge::LogicalInput &input,
    SokuRLBridge::PlayerState &state)
{
    std::memset(&state, 0, sizeof(state));
    state.characterId = manager.characterIndex;
    state.x = manager.objectBase.position.x;
    state.y = manager.objectBase.position.y;
    state.speedX = manager.objectBase.speed.x;
    state.speedY = manager.objectBase.speed.y;
    state.gravity = manager.objectBase.gravity;
    state.facing = manager.objectBase.direction;
    state.hp = manager.objectBase.hp;
    state.spirit = static_cast<std::int16_t>(manager.currentSpirit);
    state.maxSpirit = static_cast<std::int16_t>(manager.maxSpirit);
    state.cardGauge = manager.cardGauge;
    state.cardCount = manager.cardCount;
    captureHand(manager, state);
    state.actionId = static_cast<std::uint32_t>(manager.objectBase.action);
    state.sequenceId = manager.objectBase.actionBlockId;
    state.subsequenceId = manager.objectBase.animationCounter;
    state.animationFrame = manager.objectBase.frameData ? manager.objectBase.frameData->number : 0;
    state.elapsedInSubsequence = manager.objectBase.frameCount;
    state.hitstop = manager.objectBase.hitstop;
    state.untech = manager.untech;
    state.comboRate = manager.combo.rate;
    state.comboCount = manager.combo.nbHits;
    state.comboDamage = manager.combo.damages;
    state.comboLimit = manager.combo.limit;
    state.spiritRegenDelay = manager.spiritRegenDelay;
    state.timeStop = manager.timeStop;
    state.airdashCount = manager.airdashCount;
    state.meleeInvulTimer = manager.meleeInvulTimer;
    state.grabInvulTimer = manager.grabInvulTimer;
    state.projectileInvulTimer = manager.projectileInvulTimer;
    state.speedPower = manager.speedPower;
    state.attackPower = manager.attackPower;
    state.defensePower = manager.defensePower;
    for (int i = 0; i < 16; ++i)
        state.skillLevels[i] = manager.skillLevels[i];
    state.hitBoxCount = manager.objectBase.hitBoxCount;
    state.hurtBoxCount = manager.objectBase.hurtBoxCount;
    if (manager.objectBase.frameData) {
        state.airborne = manager.objectBase.frameData->frameFlags.airborne ? 1U : 0U;
        state.frameFlags = manager.objectBase.frameData->frameFlags.value;
        state.attackFlags = manager.objectBase.frameData->attackFlags.value;
    }
    state.objectCount = manager.objects.list.size;
    state.input = input;
}

SokuRLBridge::RawFrameState captureState(SokuLib::BattleManager *manager, std::uint64_t frame)
{
    SokuRLBridge::RawFrameState state{};
    state.frameId = frame;
    state.segmentId = g_segmentId;
    state.sceneId = *reinterpret_cast<const std::uint32_t *>(SokuLib::ADDR_SCENE_ID);
    state.battleMode = static_cast<std::uint32_t>(SokuLib::mainMode);
    state.battleSubMode = static_cast<std::uint32_t>(SokuLib::subMode);
    state.stageId = SokuLib::gameParams.stageId;
    state.roundId = static_cast<unsigned char>(manager->currentRound);
    state.timeElapsedRaw = *reinterpret_cast<const std::uint32_t *>(SokuLib::ADDR_TIME_ELAPSED);
    state.activeWeather = static_cast<std::uint32_t>(SokuLib::activeWeather);
    state.displayedWeather = static_cast<std::uint32_t>(SokuLib::displayedWeather);
    state.weatherCounter = SokuLib::weatherCounter;
    state.randomSeed = SokuLib::gameParams.randomSeed;
    capturePlayer(manager->leftCharacterManager, g_effectiveInputs[0], state.p1);
    capturePlayer(manager->rightCharacterManager, g_effectiveInputs[1], state.p2);
    state.p1.characterId = static_cast<std::uint32_t>(SokuLib::gameParams.leftPlayerInfo.character);
    state.p2.characterId = static_cast<std::uint32_t>(SokuLib::gameParams.rightPlayerInfo.character);
    if (SokuRLBridge::compactEnabled()) {
        SokuRLBridge::beginCompact(manager, state, captureObject);
    } else {
        captureObjects(manager->leftCharacterManager, 0, state.p1Objects,
            state.p1ObjectCount, state.p1ObjectOverflow);
        captureObjects(manager->rightCharacterManager, 1, state.p2Objects,
            state.p2ObjectCount, state.p2ObjectOverflow);
    }
    const auto hashStart = g_profileCapture ? profileClock() : 0;
    const bool hashComputed = !g_compactFast || frame % 4 == 0 || SokuRLBridge::compactFullRequested() ||
        load32(&g_control->checkpointValid) || g_reconstructing || g_originalReplayRecording ||
        load32(&g_control->traceActive);
    if (hashComputed)
        state.stateHash = stateHash(state);
    if (g_profileCapture)
        g_profile->hash += profileClock() - hashStart;
    SokuRLBridge::finishCompact(state, hashComputed);
    return state;
}

SokuRLBridge::SimpleStatePatch simplePatchFrom(const SokuRLBridge::RawFrameState &state)
{
    SokuRLBridge::SimpleStatePatch patch{};
    patch.timeElapsedRaw = state.timeElapsedRaw;
    patch.activeWeather = state.activeWeather;
    patch.displayedWeather = state.displayedWeather;
    patch.weatherCounter = state.weatherCounter;
    const auto copyPlayer = [](const SokuRLBridge::PlayerState &source,
        SokuRLBridge::SimplePlayerState &target) {
        target.x = source.x;
        target.y = source.y;
        target.speedX = source.speedX;
        target.speedY = source.speedY;
        target.facing = source.facing;
        target.hp = source.hp;
        target.spirit = source.spirit;
        target.maxSpirit = source.maxSpirit;
        target.cardGauge = source.cardGauge;
        target.cardCount = source.cardCount;
    };
    copyPlayer(state.p1, patch.p1);
    copyPlayer(state.p2, patch.p2);
    return patch;
}

void publishReconstructionFrame(const SokuRLBridge::RawFrameState &state)
{
    if (state.frameId >= SokuRLBridge::INPUT_HISTORY_CAPACITY)
        return;
    auto &target = g_mapping->history[state.frameId];
    target.p1Input = state.p1.input;
    target.p2Input = state.p2.input;
    target.simple = simplePatchFrom(state);
    target.stateHash = state.stateHash;
}

void applySimplePlayerState(SokuLib::CharacterManager &manager,
    const SokuRLBridge::SimplePlayerState &state)
{
    manager.objectBase.position.x = state.x;
    manager.objectBase.position.y = state.y;
    manager.objectBase.speed.x = state.speedX;
    manager.objectBase.speed.y = state.speedY;
    manager.objectBase.direction = static_cast<SokuLib::Direction>(state.facing);
    manager.objectBase.hp = static_cast<short>(state.hp);
    manager.currentSpirit = static_cast<unsigned short>(static_cast<std::int16_t>(state.spirit));
    manager.maxSpirit = static_cast<unsigned short>(static_cast<std::int16_t>(state.maxSpirit));
    manager.cardGauge = static_cast<unsigned short>(state.cardGauge);
    manager.cardCount = static_cast<unsigned char>(state.cardCount);
}

bool isValidSimplePlayerState(const SokuRLBridge::SimplePlayerState &state)
{
    constexpr auto minimum = std::numeric_limits<std::int16_t>::min();
    constexpr auto maximum = std::numeric_limits<std::int16_t>::max();
    return state.spirit >= minimum && state.spirit <= maximum &&
        state.maxSpirit >= minimum && state.maxSpirit <= maximum;
}

void applySimpleState(SokuLib::BattleManager &manager,
    const SokuRLBridge::SimpleStatePatch &state)
{
    *reinterpret_cast<std::uint32_t *>(SokuLib::ADDR_TIME_ELAPSED) = state.timeElapsedRaw;
    SokuLib::activeWeather = static_cast<SokuLib::Weather>(state.activeWeather);
    SokuLib::displayedWeather = static_cast<SokuLib::Weather>(state.displayedWeather);
    SokuLib::weatherCounter = static_cast<unsigned short>(state.weatherCounter);
    applySimplePlayerState(manager.leftCharacterManager, state.p1);
    applySimplePlayerState(manager.rightCharacterManager, state.p2);
}

void publishLatest(const SokuRLBridge::RawFrameState &state)
{
    beginStatusWrite();
    g_control->currentFrame = state.frameId;
    g_control->latest = state;
    g_control->recordedFrames = g_history.empty() ? 0 : g_history.size();
    g_control->stepsRemaining = g_stepsRemaining;
    endStatusWrite();
}

void pushRing(const SokuRLBridge::RawFrameState &state)
{
    const auto write = load32(&g_control->ringWriteSeq);
    const auto read = load32(&g_control->ringReadSeq);
    if (write - read >= SokuRLBridge::FRAME_RING_CAPACITY) {
        InterlockedIncrement(reinterpret_cast<volatile LONG *>(&g_control->droppedFrames));
        return;
    }
    g_mapping->frames[write % SokuRLBridge::FRAME_RING_CAPACITY] = state;
    MemoryBarrier();
    store32(&g_control->ringWriteSeq, write + 1);
}

bool isValidTraceConfig(const SokuRLBridge::TraceConfig &config)
{
    return !config.enabled ||
        (g_nativeTracing && config.endFrame >= config.startFrame &&
            (!config.maxEvents || config.maxEvents <= SokuRLBridge::TRACE_RING_CAPACITY));
}

void configureTrace(const SokuRLBridge::TraceConfig &config)
{
    g_control->traceActive = config.enabled ? 1U : 0U;
    g_control->traceReadSeq = 0;
    g_control->traceWriteSeq = 0;
    g_control->traceDroppedEvents = 0;
}

void pushTraceEvent(const SokuRLBridge::TraceEvent &event)
{
    if (!g_traceMapping || !load32(&g_control->traceActive))
        return;
    const auto &config = g_control->traceConfig;
    if (event.frameId < config.startFrame || event.frameId > config.endFrame)
        return;
    if (config.functionAddress != SokuRLBridge::TRACE_ANY &&
        event.functionAddress != config.functionAddress)
        return;
    if (config.subjectPointer != SokuRLBridge::TRACE_ANY &&
        event.subject != config.subjectPointer)
        return;
    const auto write = load32(&g_control->traceWriteSeq);
    if (config.maxEvents && write >= config.maxEvents) {
        store32(&g_control->traceActive, 0);
        return;
    }
    const auto read = load32(&g_control->traceReadSeq);
    if (write - read >= SokuRLBridge::TRACE_RING_CAPACITY) {
        InterlockedIncrement(reinterpret_cast<volatile LONG *>(&g_control->traceDroppedEvents));
        return;
    }
    g_traceMapping->traceEvents[write % SokuRLBridge::TRACE_RING_CAPACITY] = event;
    MemoryBarrier();
    store32(&g_control->traceWriteSeq, write + 1);
}

void appendRecordedFrame(const SokuRLBridge::RawFrameState &state)
{
    if (load32(&g_control->checkpointValid)) {
        if (g_history.size() != state.frameId) {
            invalidateCheckpoint(SokuRLBridge::ResultCode::CheckpointInvalidated);
        } else if (g_history.size() < (g_branchContinuation ? 8192U : SokuRLBridge::INPUT_HISTORY_CAPACITY)) {
            // Branch snapshots use the provider's state, not the shared replay
            // array. Keep the default/shared 4096-frame ABI unchanged.
            g_history.push_back(state);
            publishReconstructionFrame(state);
        } else {
            invalidateCheckpoint(SokuRLBridge::ResultCode::HistoryFull);
        }
    }
    publishLatest(state);
    if (!g_compactFast || state.stateHash)
        pushRing(state);
}

void clearControlledInput(SokuRLBridge::ResultCode result, bool neutral)
{
    SokuRLBridge::stopRealtime();
    g_countedInputs[0]={}; g_countedInputs[1]={};
    g_activeInputs[0] = {};
    g_activeInputs[1] = {};
    g_activeInputMask = 0;
    g_activeInputFrames = 0;
    g_activeInputEnabled = false;
    g_neutralPending = neutral;
    store32(&g_control->inputFramesRemaining, 0);
    publishResult(result);
}

void humanMenuBoundary()
{
    if (!g_humanMatch) return;
    if (g_battleActive || g_humanFinished) {
        clearControlledInput(SokuRLBridge::ResultCode::Released, false);
        g_battleActive = false;
        g_humanFinished = false;
        g_stepsRemaining = 0;
        g_paused = false;
        setCheckpointValid(false);
        store32(&g_control->inGameplay, 0);
    }
}

bool isSupportedFixedWeather(std::uint32_t weather)
{
    // Wire zero releases the lock. The value after Clear encodes Sunny (ID 0).
    return weather <= SokuLib::WEATHER_CLEAR + 1;
}

void enforceFixedWeather()
{
    if (!g_fixedWeather)
        return;
    const auto target = g_fixedWeather == SokuLib::WEATHER_CLEAR + 1
        ? SokuLib::WEATHER_SUNNY : static_cast<SokuLib::Weather>(g_fixedWeather);
    if (SokuLib::activeWeather != target || SokuLib::displayedWeather != target)
        reinterpret_cast<ActivateWeatherFunction>(ACTIVATE_WEATHER)(target, true);
    SokuLib::activeWeather = target;
    SokuLib::displayedWeather = target;
    SokuLib::weatherCounter = target == SokuLib::WEATHER_CLEAR ? 0 : 750;
    if (SokuLib::practiceSettings)
        SokuLib::practiceSettings->weather = target;
}

bool captureBranchCheckpoint(bool replace)
{
    if (!g_resetCapture || !g_paused || g_stepsRemaining || g_currentFrame < 1 ||
        (g_captureImages && !(g_branchContinuation && g_captureStateOnly)) ||
        g_nativeTracing || g_history.size() <= g_currentFrame ||
        !g_vsBootstrapArmed || !isLocalVersusGameplay())
        return false;
    if (g_resetCaptured) {
        if (!replace)
            return true;
        if (!g_resetRelease || !g_resetRelease())
            return false;
        g_resetCaptured = false;
    }
    if (g_branchContinuation && !SokuRLBridge::saveCombatCheckpoint())
        return false;
    if (!g_resetCapture())
        return false;
    g_savedFrame = g_currentFrame;
    for (int player = 0; player < 2; ++player) {
        g_savedEffectiveInputs[player] = g_effectiveInputs[player];
        g_savedActiveInputs[player] = g_activeInputs[player];
        g_savedCountedInputs[player] = g_countedInputs[player];
    }
    g_savedInputMask = g_activeInputMask;
    g_savedInputFrames = g_activeInputFrames;
    g_savedInputEnabled = g_activeInputEnabled;
    g_savedNeutralPending = g_neutralPending;
    g_savedIdentity = g_checkpoint;
    g_savedFixedWeather = g_fixedWeather;
    g_resetCaptured = true;
    g_resetInvalid = false;
    return true;
}

void consumeCommand(bool gameplay)
{
    SokuRLBridge::pollRealtime(gameplay, !g_reconstructing && !g_paused && !g_stepsRemaining);
    const auto sequence = load32(&g_control->commandSeq);
    if (sequence == g_lastCommandSeq)
        return;
    MemoryBarrier();
    const auto type = static_cast<SokuRLBridge::CommandType>(load32(&g_control->commandType));
    const auto input = g_control->commandInput;
    const auto inputP2 = g_control->commandInputP2;
    const auto duration = g_control->durationFrames;
    const auto argument = g_control->commandArgument;
    g_lastCommandSeq = sequence;
    // The existing control channel wins explicitly; never mix Step/Reset and realtime.
    if (SokuRLBridge::realtimeEnabled()) {
        SokuRLBridge::stopRealtime();
        g_activeInputEnabled=false;g_activeInputMask=0;g_activeInputFrames=0;
        g_neutralPending=true;
    }

    // Counter accumulator is external to the original rollback snapshot.
    // Keep legacy rewind behavior intact; opt-in counters require a fresh episode.
    if (g_nativeInputCounters && (type==SokuRLBridge::CommandType::GotoFrame ||
            type==SokuRLBridge::CommandType::EstablishCheckpoint ||
            (!g_branchContinuation && (type==SokuRLBridge::CommandType::FastReset ||
            type==SokuRLBridge::CommandType::SaveBranchCheckpoint)))) {
        publishResult(SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
        acknowledge(sequence);
        return;
    }

    if (g_resetInvalid && type != SokuRLBridge::CommandType::ResetEpisode) {
        publishResult(SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
        acknowledge(sequence);
        return;
    }

    if (type == SokuRLBridge::CommandType::ConfigureTrace &&
        isValidTraceConfig(g_control->traceConfig)) {
        configureTrace(g_control->traceConfig);
        publishResult(SokuRLBridge::ResultCode::Complete);
    } else if (type == SokuRLBridge::CommandType::SetFixedWeather &&
        isSupportedFixedWeather(duration)) {
        g_fixedWeather = duration;
        if (gameplay)
            enforceFixedWeather();
        publishResult(SokuRLBridge::ResultCode::Complete);
    } else if (type == SokuRLBridge::CommandType::Release) {
        clearControlledInput(SokuRLBridge::ResultCode::Released, gameplay);
    } else if (!gameplay) {
        publishResult(SokuRLBridge::ResultCode::NotInGameplay);
    } else if (type == SokuRLBridge::CommandType::SaveBranchCheckpoint) {
        publishResult(captureBranchCheckpoint(true) ? SokuRLBridge::ResultCode::Complete :
            SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
    } else if (type == SokuRLBridge::CommandType::FastReset) {
        if (!gameplay || !g_paused || g_stepsRemaining || !g_resetCaptured ||
            duration != 0 || argument != 0 || g_history.size() <= g_savedFrame ||
            !g_resetRestore || !g_resetAudit) {
            publishResult(SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
        } else if (!g_resetRestore()) {
            g_resetInvalid = true;
            publishResult(SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
        } else {
            bool auditOk = g_resetAudit() == 1;
            g_resetInvalid = !auditOk;
            g_checkpoint = g_savedIdentity;
            g_fixedWeather = g_savedFixedWeather;
            ++g_segmentId;
            if (g_branchContinuation && !SokuRLBridge::restoreCombatCheckpoint(g_segmentId))
                auditOk=false;
            g_resetInvalid = !auditOk;
            g_currentFrame = g_savedFrame;
            g_stepsRemaining = 0;
            for (int player = 0; player < 2; ++player) {
                g_effectiveInputs[player] = g_savedEffectiveInputs[player];
                g_activeInputs[player] = g_savedActiveInputs[player];
                g_countedInputs[player] = g_savedCountedInputs[player];
            }
            g_activeInputEnabled = g_savedInputEnabled;
            g_activeInputMask = g_savedInputMask;
            g_activeInputFrames = g_savedInputFrames;
            g_neutralPending = g_savedNeutralPending;
            store32(&g_control->inputFramesRemaining, g_activeInputFrames);
            store32(&g_control->ringReadSeq, 0);
            store32(&g_control->ringWriteSeq, 0);
            store32(&g_control->droppedFrames, 0);
            g_history.resize(static_cast<std::size_t>(g_savedFrame + 1));
            auto restored = captureState(&SokuLib::getBattleMgr(), g_savedFrame);
            g_history.back() = restored;
            publishLatest(restored);
            pushRing(restored);
            SokuRLBridge::resetImageCapture();
            if (g_branchContinuation && g_captureStateOnly)
                SokuRLBridge::captureImage(g_savedFrame);
            if (!auditOk)
                setCheckpointValid(false);
            publishResult(auditOk ? SokuRLBridge::ResultCode::Complete :
                SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
        }
    } else if (type == SokuRLBridge::CommandType::ResetEpisode &&
        g_vsBootstrapArmed && (isLocalVersusGameplay() || (g_nativeCpu && isSupportedGameplay())) &&
        argument < 0xFFFFFFFFULL) {
        if (SokuRLBridge::freshResetEnabled() &&
            !SokuRLBridge::canStartFreshWorld(&SokuLib::getBattleMgr())) {
            publishResult(SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
            acknowledge(sequence);
            return;
        }
        if (g_resetRelease && !g_resetRelease()) {
            publishResult(SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
            acknowledge(sequence);
            return;
        }
        g_resetCaptured = false;
        g_resetInvalid = false;
        g_vsSeed = static_cast<std::uint32_t>(argument);
        g_vsSeedRequested = true;
        g_episodeResetRequested = true;
        // A completed training BO3 holds its final capture until an explicit
        // ResetEpisode. Release that latch only after reset validation above;
        // otherwise battleOnProcess would return before servicing this reset.
        // Human MATCH retains its separate postmatch release/menu lifecycle.
        if (g_trainingMatch)
            g_humanFinished = false;
        g_paused = true;
        g_stepsRemaining = 0;
        clearControlledInput(SokuRLBridge::ResultCode::Restarting, true);
    } else if (type == SokuRLBridge::CommandType::Input && isValidInput(input, duration)) {
        g_activeInputs[0] = toKeyInput(input);
        g_activeInputMask = 1;
        g_activeInputFrames = duration;
        g_activeInputEnabled = true;
        g_neutralPending = false;
        store32(&g_control->inputFramesRemaining, duration);
        publishResult(SokuRLBridge::ResultCode::Accepted);
    } else if (type == SokuRLBridge::CommandType::Run) {
        g_paused = false;
        g_stepsRemaining = 0;
        publishResult(SokuRLBridge::ResultCode::Accepted);
    } else if (type == SokuRLBridge::CommandType::Pause) {
        g_paused = true;
        g_stepsRemaining = 0;
        publishResult(SokuRLBridge::ResultCode::Complete);
    } else if (type == SokuRLBridge::CommandType::StepFrames && duration > 0 && duration <= 10000) {
        g_paused = true;
        g_stepsRemaining = duration;
        publishResult(SokuRLBridge::ResultCode::Accepted);
    } else if (type == SokuRLBridge::CommandType::StepWithInputs &&
        isValidInput(input, 1) && isValidInput(inputP2, 1)) {
        g_activeInputs[0] = toKeyInput(input);
        g_activeInputs[1] = toKeyInput(inputP2);
        // Native VSCOM owns the right player. Neutral is not a CPU input policy.
        g_activeInputMask = g_nativeCpu ? 1U : 3U;
        g_activeInputFrames = 1;
        g_activeInputEnabled = true;
        g_neutralPending = false;
        g_paused = true;
        g_stepsRemaining = 1;
        store32(&g_control->inputFramesRemaining, 1);
        publishResult(SokuRLBridge::ResultCode::Accepted);
    } else if (type == SokuRLBridge::CommandType::ForfeitRound && g_trainingMatch &&
        g_paused && !g_stepsRemaining && argument < 2 && !g_humanFinished) {
        auto &manager = SokuLib::getBattleMgr();
        auto &loser = argument == 0 ? manager.leftCharacterManager : manager.rightCharacterManager;
        // TH123 1.10a: original lethal path 47B133/47B141 calls this slot
        // with the losing character. SokuLib's no-argument +2C declaration
        // is not its real ABI: 481AA0 takes one argument and returns with ret4.
        using MarkDefeated = void (__thiscall *)(SokuLib::BattleManager *, SokuLib::CharacterManager *);
        const auto helper = (*reinterpret_cast<void ***>(&manager))[0x2C / sizeof(void *)];
        if (helper != reinterpret_cast<void *>(0x481AA0) ||
            manager.leftCharacterManager.objectBase.hp <= 0 ||
            manager.rightCharacterManager.objectBase.hp <= 0 ||
            manager.leftCharacterManager.score >= 2 || manager.rightCharacterManager.score >= 2) {
            publishResult(SokuRLBridge::ResultCode::InvalidCommand);
        } else {
            loser.objectBase.hp = 0;
            reinterpret_cast<MarkDefeated>(helper)(&manager, &loser);
            // The original 97->99->199 defeat animation marks round readiness.
            // Marking defeat alone scores the round but leaves an idle loser
            // unable to finish it. Use the original setter, not raw action/score writes.
            using SetAction = void (__thiscall *)(SokuLib::CharacterManager *, unsigned short);
            const auto setAction = (*reinterpret_cast<void ***>(&loser))[0x08 / sizeof(void *)];
            reinterpret_cast<SetAction>(setAction)(&loser, SokuLib::ACTION_KNOCKED_DOWN);
            clearControlledInput(SokuRLBridge::ResultCode::Released, false);
            const auto patched = captureState(&manager, g_currentFrame);
            publishLatest(patched);
            pushRing(patched);
            publishResult(SokuRLBridge::ResultCode::Complete);
        }
    } else if (type == SokuRLBridge::CommandType::ApplySimpleState && g_paused &&
        !g_stepsRemaining && isValidSimplePlayerState(g_control->commandPatch.p1) &&
        isValidSimplePlayerState(g_control->commandPatch.p2)) {
        auto &manager = SokuLib::getBattleMgr();
        applySimpleState(manager, g_control->commandPatch);
        SokuRLBridge::invalidateCompactGeometry();
        const auto patched = captureState(&manager, g_currentFrame);
        publishLatest(patched);
        pushRing(patched);
        publishResult(SokuRLBridge::ResultCode::Complete);
    } else if (type == SokuRLBridge::CommandType::EstablishCheckpoint && !g_battleActive) {
        g_checkpointArmed = true;
        g_paused = true;
        publishResult(SokuRLBridge::ResultCode::Accepted);
    } else if (type == SokuRLBridge::CommandType::EstablishCheckpoint) {
        publishResult(SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
    } else if (type == SokuRLBridge::CommandType::GotoFrame) {
        (void)argument;
        publishResult(SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
    } else {
        publishResult(SokuRLBridge::ResultCode::InvalidCommand);
    }
    acknowledge(sequence);
}

int playerIndexFor(SokuLib::KeymapManager *self)
{
    if (!isSupportedGameplay())
        return -1;
    if (self == *reinterpret_cast<SokuLib::KeymapManager **>(P1_KEYMAP_MANAGER_PTR))
        return 0;
    if (self == *reinterpret_cast<SokuLib::KeymapManager **>(P2_KEYMAP_MANAGER_PTR))
        return 1;
    auto &manager = SokuLib::getBattleMgr();
    const auto left = manager.leftCharacterManager.keyManager;
    const auto right = manager.rightCharacterManager.keyManager;
    if (left && left->keymapManager == self)
        return 0;
    if (right && right->keymapManager == self)
        return 1;
    return -1;
}

bool originalReplayInputReady()
{
    if (!g_originalReplayRecording || !isLocalVersusGameplay())
        return true;
    // Same original record/deque layout as OriginalReplayReader. The native
    // recorder excludes the intro; injected actions must not precede its stream.
    const auto record = *reinterpret_cast<const std::uintptr_t *>(0x00898718 + 0x104);
    return record && *reinterpret_cast<const std::uint32_t *>(record + 0x4C) != 0;
}

bool controlledRecordingInputReady()
{
    return g_inSimulationUpdate ? g_recordingFrameReady : originalReplayInputReady();
}

void __fastcall keymapManagerSetInputs(SokuLib::KeymapManager *self)
{
    const auto identityPlayer=playerIndexFor(self);
    SokuRLBridge::traceInputIdentity("KEYMAP_BEFORE",g_currentFrame+(g_inSimulationUpdate?1:0),
        g_segmentId,identityPlayer,&self->input);
    const bool traceReplayInput = SokuRLBridge::replayInputCaptureEnabled() &&
        g_control && isSupportedGameplay() && SokuLib::subMode==SokuLib::BATTLE_SUBMODE_REPLAY;
    const auto replaySeat = traceReplayInput ? playerIndexFor(self) : -1;
    const auto replayBoundary = []() -> SokuRLBridge::ReplayInputBoundary {
        const auto record=*reinterpret_cast<const std::uint32_t *>(0x00898718+0x104);
        return {record,record ? *reinterpret_cast<const std::uint32_t *>(record+0x4C) : UINT32_MAX};
    };
    const auto replayBefore = traceReplayInput ? replayBoundary() : SokuRLBridge::ReplayInputBoundary{};
    (self->*g_originalSetInputs)();
    SokuRLBridge::traceInputIdentity("KEYMAP_ORIGINAL_AFTER",g_currentFrame+(g_inSimulationUpdate?1:0),
        g_segmentId,identityPlayer,&self->input);
    if (traceReplayInput)
        SokuRLBridge::captureReplayInput(replaySeat>=0 ? static_cast<unsigned>(replaySeat) : 2U,g_currentFrame,
            g_segmentId,g_inSimulationUpdate,self,replayBefore,replayBoundary(),toLogicalInput(self->input));
    if (!g_control)
        return;
    if (*reinterpret_cast<const int *>(SokuLib::ADDR_SCENE_ID) == 3) {
        const auto sequence = load32(&g_control->commandSeq);
        if (sequence != g_lastCommandSeq) {
            MemoryBarrier();
            const auto type = static_cast<SokuRLBridge::CommandType>(load32(&g_control->commandType));
            if (type == SokuRLBridge::CommandType::MenuConfirm) {
                self->input.a = 1;
                g_lastCommandSeq = sequence;
                publishResult(SokuRLBridge::ResultCode::Complete);
                acknowledge(sequence);
            } else if (type == SokuRLBridge::CommandType::SetFixedWeather &&
                isSupportedFixedWeather(g_control->durationFrames)) {
                g_fixedWeather = g_control->durationFrames;
                g_lastCommandSeq = sequence;
                publishResult(SokuRLBridge::ResultCode::Complete);
                acknowledge(sequence);
            } else if (type == SokuRLBridge::CommandType::EstablishCheckpoint) {
                const auto seed = g_control->commandArgument;
                if (SokuLib::practiceSettings)
                    SokuLib::practiceSettings->state = SokuLib::DUMMY_STATE_2P_CONTROL;
                g_checkpointSeedRequested = seed != SokuRLBridge::NO_FRAME;
                if (g_checkpointSeedRequested) {
                    g_requestedCheckpointSeed = static_cast<std::uint32_t>(seed);
                    SokuLib::gameParams.randomSeed = g_requestedCheckpointSeed;
                }
                g_checkpointArmed = true;
                g_paused = true;
                g_lastCommandSeq = sequence;
                publishResult(SokuRLBridge::ResultCode::Accepted);
                acknowledge(sequence);
            }
        }
        return;
    }
    const auto player = playerIndexFor(self);
    if (player < 0)
        return;
    if (g_nativeCpu && player == 1)
        return;
    if (!controlledRecordingInputReady()) {
        self->input = {};
        g_effectiveInputs[player] = {};
        return;
    }

    const auto pendingSequence = load32(&g_control->commandSeq);
    if (pendingSequence != g_lastCommandSeq) {
        MemoryBarrier();
        const auto pendingType = static_cast<SokuRLBridge::CommandType>(
            load32(&g_control->commandType));
        if (pendingType == SokuRLBridge::CommandType::StepWithInputs) {
            const auto pending = player == 0 ? g_control->commandInput :
                g_control->commandInputP2;
            self->input = toKeyInput(pending);
            suppressCardInputs(self->input);
            g_effectiveInputs[player] = toLogicalInput(self->input);
            return;
        }
    }
    if (!g_inSimulationUpdate)
        return;

    if (g_reconstructing && g_replayInputFrame < g_history.size()) {
        const auto replayIndex = static_cast<std::size_t>(g_replayInputFrame);
        const auto &recorded = player == 0 ? g_history[replayIndex].p1.input :
            g_history[replayIndex].p2.input;
        self->input = toKeyInput(recorded);
    } else if (g_activeInputEnabled && (g_activeInputMask & (1U << player)) &&
        g_activeInputFrames) {
        self->input = g_nativeInputCounters ? g_countedInputs[player] : g_activeInputs[player];
    } else if (player == 0) {
        if (g_neutralPending) {
            self->input = {};
            g_neutralPending = false;
        }
    }
    suppressCardInputs(self->input);
    g_effectiveInputs[player] = toLogicalInput(self->input);
    SokuRLBridge::traceInputIdentity("KEYMAP_INJECTED",g_currentFrame+(g_inSimulationUpdate?1:0),
        g_segmentId,player,&g_activeInputs[player],&g_countedInputs[player],&self->input);
}

void applySimulationInputs(SokuLib::BattleManager *manager)
{
    SokuLib::KeyInput inputs[2]{};
    std::uint32_t mask = 0;
    if (g_reconstructing && g_replayInputFrame < g_history.size()) {
        const auto &recorded = g_history[static_cast<std::size_t>(g_replayInputFrame)];
        inputs[0] = toKeyInput(recorded.p1.input);
        inputs[1] = toKeyInput(recorded.p2.input);
        mask = 3;
    } else if (g_activeInputEnabled && g_activeInputFrames) {
        inputs[0] = g_activeInputs[0];
        inputs[1] = g_activeInputs[1];
        mask = g_activeInputMask;
    }
    if (!mask)
        return;

    SokuLib::CharacterManager *characters[2] = {
        &manager->leftCharacterManager, &manager->rightCharacterManager};
    for (int player = 0; player < 2; ++player) {
        if (!(mask & (1U << player)))
            continue;
        auto *character = characters[player];
        SokuRLBridge::traceInputIdentity("APPLY_BEFORE",g_currentFrame+1,g_segmentId,player,
            &inputs[player],&g_countedInputs[player],&character->keyMap);
        if (!g_recordingFrameReady)
            inputs[player] = {};
        suppressCardInputs(inputs[player]);
        const auto logical=toLogicalInput(inputs[player]);
        SokuRLBridge::traceInputIdentity("APPLY_LOGICAL",g_currentFrame+1,g_segmentId,player,
            &inputs[player]);
        if (g_nativeInputCounters && !g_reconstructing) {
            SokuRLBridge::advanceInputCounters(g_countedInputs[player],inputs[player]);
            inputs[player]=g_countedInputs[player];
        }
        // The recording path must let the engine latch the previous keyMap and
        // compute release edges. Overwriting it early erases e.g. B-up in hitstop.
        if (!g_originalReplayRecording)
            character->keyMap = inputs[player];
        if (character->keyManager && character->keyManager->keymapManager)
            character->keyManager->keymapManager->input = inputs[player];
        g_effectiveInputs[player] = logical;
        SokuRLBridge::traceInputIdentity("APPLY_AFTER",g_currentFrame+1,g_segmentId,player,
            &inputs[player],&character->keyMap,
            character->keyManager && character->keyManager->keymapManager ? &character->keyManager->keymapManager->input : nullptr);
    }
}

int callSimulationUpdate(SokuLib::BattleManager *manager)
{
    if (SokuRLBridge::realtimeEnabled()) {
        g_activeInputs[0]=toKeyInput(SokuRLBridge::realtimeBeforeFrame());
        g_activeInputMask=1;g_activeInputFrames=1;g_activeInputEnabled=true;
        g_neutralPending=false;
    }
    enforceFixedWeather();
    if (isPracticeGameplay() && SokuLib::practiceSettings)
        SokuLib::practiceSettings->state = SokuLib::DUMMY_STATE_2P_CONTROL;
    g_effectiveInputs[0] = {};
    g_effectiveInputs[1] = {};
    g_recordingFrameReady = originalReplayInputReady();
    applySimulationInputs(manager);
    g_inSimulationUpdate = true;
    SokuRLBridge::beginCombatFrame(manager, g_currentFrame+1, g_segmentId);
    const auto result = (manager->*g_originalBattleManagerProcess)();
    SokuRLBridge::endCombatFrame();
    if (SokuRLBridge::realtimeEnabled()) SokuRLBridge::realtimeAfterFrame(g_currentFrame+1);
    g_inSimulationUpdate = false;
    enforceFixedWeather();
    if (!g_reconstructing && g_activeInputEnabled && g_activeInputFrames) {
        --g_activeInputFrames;
        store32(&g_control->inputFramesRemaining, g_activeInputFrames);
        if (!g_activeInputFrames) {
            g_activeInputEnabled = false;
            g_activeInputMask = 0;
            g_neutralPending = true;
            publishResult(SokuRLBridge::ResultCode::Complete);
        }
    }
    return result;
}

bool initializeRestartedBattle(SokuLib::BattleManager *manager)
{
    if (!g_awaitingRestart)
        return false;
    g_awaitingRestart = false;
    ++g_segmentId;
    g_currentFrame = 0;
    g_stepsRemaining = 0;
    g_paused = true;
    g_effectiveInputs[0] = {};
    g_effectiveInputs[1] = {};
    auto initial = captureState(manager, 0);

    if (g_establishAfterRestart) {
        g_history.clear();
        g_history.push_back(initial);
        publishReconstructionFrame(initial);
        setCheckpointValid(true);
        store32(&g_control->validationState,
            static_cast<std::uint32_t>(SokuRLBridge::ValidationState::Unknown));
        g_control->lastVerifiedFrame = SokuRLBridge::NO_FRAME;
        g_control->firstDivergentFrame = SokuRLBridge::NO_FRAME;
        publishLatest(initial);
        pushRing(initial);
        publishResult(SokuRLBridge::ResultCode::Complete);
        return true;
    }

    g_reconstructing = true;
    store32(&g_control->reconstructing, 1);
    store32(&g_control->runState, static_cast<std::uint32_t>(SokuRLBridge::RunState::Reconstructing));
    std::uint64_t lastVerified = SokuRLBridge::NO_FRAME;
    std::uint64_t firstDivergent = SokuRLBridge::NO_FRAME;
    if (g_history.empty() || initial.stateHash != g_history[0].stateHash) {
        firstDivergent = 0;
    } else {
        lastVerified = 0;
        for (std::uint64_t frame = 1; frame <= g_reconstructionTarget; ++frame) {
            g_replayInputFrame = frame;
            const auto result = callSimulationUpdate(manager);
            g_currentFrame = frame;
            auto reconstructed = captureState(manager, frame);
            publishLatest(reconstructed);
            const auto historyIndex = static_cast<std::size_t>(frame);
            if (reconstructed.stateHash != g_history[historyIndex].stateHash) {
                firstDivergent = frame;
                break;
            }
            lastVerified = frame;
            if (result > 0 && result < 4 && frame != g_reconstructionTarget) {
                firstDivergent = frame;
                break;
            }
        }
    }
    g_reconstructing = false;
    store32(&g_control->reconstructing, 0);
    g_control->lastVerifiedFrame = lastVerified;
    g_control->firstDivergentFrame = firstDivergent;
    if (firstDivergent != SokuRLBridge::NO_FRAME) {
        store32(&g_control->validationState,
            static_cast<std::uint32_t>(SokuRLBridge::ValidationState::Diverged));
        publishResult(SokuRLBridge::ResultCode::Diverged);
    } else {
        store32(&g_control->validationState,
            static_cast<std::uint32_t>(SokuRLBridge::ValidationState::Deterministic));
        publishResult(SokuRLBridge::ResultCode::Complete);
    }
    return true;
}

int __fastcall battleManagerOnProcess(SokuLib::BattleManager *manager)
{
    if (!g_control)
        return (manager->*g_originalBattleManagerProcess)();
    // MATCH patch launches the original title with no VS bootstrap. Only local
    // VS Player battles belong to the policy; other native modes stay hands-off.
    if (g_humanMatch && !g_vsBootstrapArmed && !isLocalVersusGameplay()) {
        humanMenuBoundary();
        publishHumanState(0);
        return (manager->*g_originalBattleManagerProcess)();
    }
    const bool gameplay = isSupportedGameplay();
    store32(&g_control->inGameplay, gameplay ? 1U : 0U);
    if (gameplay && g_resetCapture && !g_resetCaptured && g_currentFrame == 1 &&
        g_paused && !g_stepsRemaining && !g_captureImages)
        captureBranchCheckpoint(false);
    consumeCommand(gameplay);
    if ((g_humanMatch || g_trainingMatch) && g_humanFinished) {
        publishHumanState(3, manager);
        if (g_paused) {
            store32(&g_control->runState, static_cast<std::uint32_t>(SokuRLBridge::RunState::Paused));
            return 0;
        }
        store32(&g_control->runState, static_cast<std::uint32_t>(SokuRLBridge::RunState::Running));
        return (manager->*g_originalBattleManagerProcess)();
    }
    if (g_episodeResetRequested)
        return 0;
    if (!gameplay) {
        g_battleActive = false;
        invalidateCheckpoint(SokuRLBridge::ResultCode::CheckpointInvalidated);
        return (manager->*g_originalBattleManagerProcess)();
    }
    if (!g_battleActive) {
        if (g_trainingMatch) {
            // Initial launch needs a nonzero match identity. ResetEpisode and
            // restart already advance it; incrementing again breaks the public
            // exact next-segment reset acknowledgement.
            if (g_segmentId == 0)
                ++g_segmentId;
            g_humanFinished = false;
        }
        if (g_humanMatch) {
            ++g_segmentId;
            g_humanFinished = false;
            g_checkpointArmed = true;
            g_checkpointSeedRequested = false;
            clearControlledInput(SokuRLBridge::ResultCode::Released, false);
            store32(&g_control->ringReadSeq, 0);
            store32(&g_control->ringWriteSeq, 0);
            store32(&g_control->droppedFrames, 0);
            SokuRLBridge::resetImageCapture();
        }
        enforceFixedWeather();
        g_battleActive = true;
        g_currentFrame = 0;
        g_stepsRemaining = 0;
        g_effectiveInputs[0] = {};
        g_effectiveInputs[1] = {};
        if (g_checkpointArmed && isPracticeGameplay() && SokuLib::practiceSettings)
            SokuLib::practiceSettings->state = SokuLib::DUMMY_STATE_2P_CONTROL;
        if (g_checkpointArmed && g_checkpointSeedRequested)
            SokuLib::gameParams.randomSeed = g_requestedCheckpointSeed;
        const auto initial = captureState(manager, 0);
        if (g_checkpointArmed) {
            g_checkpointArmed = false;
            g_checkpointSeedRequested = false;
            g_checkpoint = readIdentity();
            g_history.clear();
            g_history.push_back(initial);
            publishReconstructionFrame(initial);
            setCheckpointValid(true);
            g_paused = true;
            store32(&g_control->validationState,
                static_cast<std::uint32_t>(SokuRLBridge::ValidationState::Unknown));
            g_control->lastVerifiedFrame = SokuRLBridge::NO_FRAME;
            g_control->firstDivergentFrame = SokuRLBridge::NO_FRAME;
            publishLatest(initial);
            pushRing(initial);
            publishResult(SokuRLBridge::ResultCode::Complete);
            store32(&g_control->runState,
                static_cast<std::uint32_t>(SokuRLBridge::RunState::Paused));
            publishHumanState(2, manager);
            return 0;
        }
        publishLatest(initial);
        pushRing(initial);
    }
    if (initializeRestartedBattle(manager) || g_restartRequested) {
        store32(&g_control->runState, static_cast<std::uint32_t>(SokuRLBridge::RunState::Paused));
        return 0;
    }
    if (load32(&g_control->checkpointValid) && !identityMatchesCheckpoint())
        invalidateCheckpoint(SokuRLBridge::ResultCode::CheckpointInvalidated);
    if (g_paused && !g_stepsRemaining) {
        if (SokuRLBridge::compactFullRequested())
            publishLatest(captureState(manager, g_currentFrame));
        store32(&g_control->runState, static_cast<std::uint32_t>(SokuRLBridge::RunState::Paused));
        return 0;
    }

    const auto updates = g_stepsRemaining ? g_stepsRemaining : 1U;
    store32(&g_control->runState, static_cast<std::uint32_t>(
        g_stepsRemaining ? SokuRLBridge::RunState::Stepping : SokuRLBridge::RunState::Running));
    int result = 0;
    for (std::uint32_t i = 0; i < updates; ++i) {
        if (load32(&g_control->checkpointValid) && g_history.size() > g_currentFrame + 1) {
            g_history.resize(static_cast<std::size_t>(g_currentFrame + 1));
            store32(&g_control->validationState,
                static_cast<std::uint32_t>(SokuRLBridge::ValidationState::Unknown));
        }
        if (g_profile) {
            const auto start = profileClock();
            result = callSimulationUpdate(manager);
            const auto afterSimulation = profileClock();
            ++g_currentFrame;
            g_profileCapture = true;
            const auto state = captureState(manager, g_currentFrame);
            g_profileCapture = false;
            const auto afterCapture = profileClock();
            appendRecordedFrame(state);
            const auto afterRecording = profileClock();
            g_profile->simulation += afterSimulation - start;
            g_profile->capture += afterCapture - afterSimulation;
            g_profile->recording += afterRecording - afterCapture;
            ++g_profile->frames;
        } else {
            result = callSimulationUpdate(manager);
            ++g_currentFrame;
            appendRecordedFrame(captureState(manager, g_currentFrame));
        }
        g_renderPending = true;
        if (g_stepsRemaining)
            --g_stepsRemaining;
        if (result > 0 && result < 4)
            break;
    }
    if (g_humanMatch || g_trainingMatch) {
        // Use the original engine's round score, never HP==0 as match completion.
        const bool decided = static_cast<unsigned char>(manager->leftCharacterManager.score) >= 2 ||
            static_cast<unsigned char>(manager->rightCharacterManager.score) >= 2;
        if (decided) {
            g_humanFinished = true;
            clearControlledInput(SokuRLBridge::ResultCode::Released, true);
            g_paused = true; // Host consumes the last frame, then Release+Run restores native flow.
            g_stepsRemaining = 0;
        }
        publishHumanState(decided ? 3U : 2U, manager);
    }
    if (g_paused || g_stepsRemaining == 0 && updates > 1) {
        g_paused = true;
        g_stepsRemaining = 0;
        store32(&g_control->runState, static_cast<std::uint32_t>(SokuRLBridge::RunState::Paused));
        publishResult(SokuRLBridge::ResultCode::Complete);
    }
    return result;
}

int __fastcall selectOnProcess(SokuLib::Select *select)
{
    humanMenuBoundary();
    if (g_checkpointArmed && !g_humanMatch && SokuLib::practiceSettings)
        SokuLib::practiceSettings->state = SokuLib::DUMMY_STATE_2P_CONTROL;
    int result;
    if (g_humanMatch && g_vsBootstrapArmed) {
        // configureVsPlayer uses the same physical keyboard for both profiles.
        // Isolate only the model's menu input for this native Select call; the
        // human keeps the original profile input and stage/music selection.
        // SokuLib Select/SelectCursor/ObjectSelect expose these borrowed keys.
        SokuLib::KeymapManager aiKeys{};
        SokuLib::KeyManager aiManager{&aiKeys};
        auto &manager = g_humanAiSeat ? select->rightKeys : select->leftKeys;
        auto &cursor = g_humanAiSeat ? select->rightCursor : select->leftCursor;
        auto &selection = g_humanAiSeat ? select->rightSelect : select->leftSelect;
        const auto selectionStage = g_humanAiSeat ? select->rightSelectionStage : select->leftSelectionStage;
        if (selectionStage < 3 && (++g_humanSelectPulse % 12) == 0)
            aiKeys.input.a = 1;
        const auto originalManager = manager;
        const auto originalCursorKeys = cursor.keys;
        const auto originalSelectionKeys = selection.keys;
        manager = &aiManager;
        cursor.keys = &aiKeys.input;
        selection.keys = &aiKeys.input;
        result = (select->*g_originalSelectProcess)();
        manager = originalManager;
        cursor.keys = originalCursorKeys;
        selection.keys = originalSelectionKeys;
    } else {
        result = (select->*g_originalSelectProcess)();
    }
    if (g_checkpointArmed && g_checkpointSeedRequested)
        SokuLib::gameParams.randomSeed = g_requestedCheckpointSeed;
    if (g_humanMatch) publishHumanState(result == SokuLib::SCENE_LOADING ? 1U : 0U);
    return result;
}

int __fastcall titleOnProcess(SokuLib::Title *title)
{
    humanMenuBoundary();
    if (g_humanMatch) publishHumanState(0);
    if (g_humanMatch) {
        const auto nativeResult = (title->*g_originalTitleProcess)();
        if (!g_vsBootstrapArmed || g_vsBootstrapComplete) return nativeResult;
        // The no-joystick local path must initialize BOTH input devices before
        // Select builds its player/profile UI (same reviewed training pointers).
        *reinterpret_cast<signed char *>(INPUT_MANAGER_CLUSTER_DEVICE) = -1;
        SokuLib::setBattleMode(SokuLib::BATTLE_MODE_VSPLAYER, SokuLib::BATTLE_SUBMODE_PLAYING2);
        configureVsPlayer(SokuLib::leftPlayerInfo, false, g_vsP1Character, g_vsP1Palette, g_vsP1Deck);
        configureVsPlayer(SokuLib::rightPlayerInfo, true, g_vsP2Character, g_vsP2Palette, g_vsP2Deck);
        g_vsBootstrapComplete = true;
        return SokuLib::SCENE_SELECT;
    }
    // Scene deletion is asynchronous. A new battle must not reuse global
    // resources while the previous battle is still destroying them.
    if (g_vsBootstrapArmed && !g_vsBootstrapComplete &&
        !SokuRLBridge::retiredBattleSceneDestroyed())
        return SokuLib::SCENE_TITLE;
    const auto result = (title->*g_originalTitleProcess)();
    if (!g_vsBootstrapArmed || g_vsBootstrapComplete)
        return result;

    *reinterpret_cast<signed char *>(INPUT_MANAGER_CLUSTER_DEVICE) = -1;
    // Native replay saving (0x43EBE0) requires submode 1, the normal offline VS path.
    SokuLib::setBattleMode(g_nativeCpu ? SokuLib::BATTLE_MODE_VSCOM : SokuLib::BATTLE_MODE_VSPLAYER,
        g_nativeCpu ? SokuLib::BATTLE_SUBMODE_PLAYING1 : SokuLib::BATTLE_SUBMODE_PLAYING2);
    configureVsPlayer(SokuLib::leftPlayerInfo, false, g_vsP1Character,
        g_vsP1Palette, g_vsP1Deck);
    configureVsPlayer(SokuLib::rightPlayerInfo, true, g_vsP2Character,
        g_vsP2Palette, g_vsP2Deck);
    if (g_nativeCpu) {
        // SokuAI TrainingMod startGame: null manager selects original CPU.
        SokuLib::rightPlayerInfo.keyManager = nullptr;
        if (g_cardsDisabled) {
            // The CPU bypasses physical-key suppression. No cards are supplied
            // at arena creation; reject the experiment if native hands refill.
            SokuLib::leftPlayerInfo.effectiveDeck.clear();
            SokuLib::rightPlayerInfo.effectiveDeck.clear();
        }
    }
    SokuLib::gameParams.stageId = static_cast<unsigned char>(g_vsStage);
    SokuLib::gameParams.musicId = static_cast<unsigned char>(g_vsMusic);
    if (g_vsSeedRequested)
        SokuLib::gameParams.randomSeed = g_vsSeed;
    if (g_vsPauseAtStart) {
        g_checkpointArmed = true;
        g_checkpointSeedRequested = g_vsSeedRequested;
        g_requestedCheckpointSeed = g_vsSeed;
        g_paused = true;
    }
    g_vsBootstrapComplete = true;
    return SokuLib::SCENE_LOADING;
}

int __fastcall battleOnProcess(SokuLib::Battle *battle)
{
    const auto result = (battle->*g_originalBattleProcess)();
    if ((g_humanMatch || g_trainingMatch) && g_humanFinished && g_paused) {
        if (g_captureStateOnly) SokuRLBridge::captureImage(g_currentFrame);
        return SokuLib::SCENE_BATTLE; // Retain the final capture until the host releases it.
    }
    if (g_episodeResetRequested) {
        const bool fresh = SokuRLBridge::freshResetEnabled();
        if (fresh) {
            SokuLib::gameParams.randomSeed = g_vsSeed;
            if (!SokuRLBridge::startFreshWorld(&SokuLib::getBattleMgr())) {
                g_episodeResetRequested = false;
                publishResult(SokuRLBridge::ResultCode::CheckpointRestoreUnsupported);
                return result;
            }
        } else {
            SokuRLBridge::retireBattleScene(battle);
        }
        // Scene reload waits for asynchronous destruction; fresh reset retains
        // the loaded scene/resources and has already used native exit/start.
        g_episodeResetRequested = false;
        g_vsBootstrapComplete = fresh;
        g_battleActive = false;
        g_checkpointArmed = fresh;
        g_checkpointSeedRequested = fresh;
        g_requestedCheckpointSeed = g_vsSeed;
        g_restartRequested = false;
        g_awaitingRestart = false;
        g_reconstructing = false;
        g_currentFrame = 0;
        ++g_segmentId;
        g_history.clear();
        g_effectiveInputs[0] = {};
        g_effectiveInputs[1] = {};
        g_neutralPending = false;
        g_renderPending = true;
        beginStatusWrite();
        g_control->inGameplay = 0;
        g_control->checkpointValid = 0;
        g_control->reconstructing = 0;
        g_control->currentFrame = 0;
        g_control->recordedFrames = 0;
        g_control->stepsRemaining = 0;
        g_control->ringReadSeq = 0;
        g_control->ringWriteSeq = 0;
        g_control->droppedFrames = 0;
        g_control->lastVerifiedFrame = SokuRLBridge::NO_FRAME;
        g_control->firstDivergentFrame = SokuRLBridge::NO_FRAME;
        endStatusWrite();
        SokuRLBridge::resetImageCapture();
        return fresh ? result : SokuLib::SCENE_TITLE;
    }
    if (g_captureStateOnly && g_battleActive && g_control && isSupportedGameplay())
        SokuRLBridge::captureImage(g_currentFrame);
    if (!g_restartRequested)
        return result;
    g_restartRequested = false;
    g_awaitingRestart = true;
    SokuLib::gameParams.randomSeed = g_checkpoint.randomSeed;
    return SokuLib::SCENE_LOADING;
}

int __fastcall battleOnRender(SokuLib::Battle *battle)
{
    const auto result = (battle->*g_originalBattleRender)();
    if (g_battleActive && g_control && isSupportedGameplay() && !((g_humanMatch || g_trainingMatch) && g_humanFinished)) {
        SokuRLBridge::captureImage(g_currentFrame);
        g_renderPending = false;
    }
    return result;
}

void closeMapping();

bool createMapping()
{
    if (!SokuRLBridge::initializeRealtime()) return false;
    wchar_t mappingName[64]{};
    if (swprintf_s(mappingName, SokuRLBridge::MAPPING_NAME_FORMAT, GetCurrentProcessId()) < 0)
        return false;
    g_fileMapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, 0,
        sizeof(SokuRLBridge::BridgeMapping), mappingName);
    if (!g_fileMapping)
        return false;
    g_mapping = static_cast<SokuRLBridge::BridgeMapping *>(MapViewOfFile(
        g_fileMapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(SokuRLBridge::BridgeMapping)));
    if (!g_mapping) {
        CloseHandle(g_fileMapping);
        g_fileMapping = nullptr;
        return false;
    }
    std::memset(g_mapping, 0, sizeof(*g_mapping));
    g_control = &g_mapping->control;
    g_control->magic = SokuRLBridge::CONTROL_MAGIC;
    g_control->version = SokuRLBridge::CONTROL_VERSION;
    g_control->structSize = sizeof(SokuRLBridge::ControlBlock);
    g_control->mappingSize = sizeof(SokuRLBridge::BridgeMapping);
    g_control->ringCapacity = SokuRLBridge::FRAME_RING_CAPACITY;
    g_control->traceCapacity = g_nativeTracing ? SokuRLBridge::TRACE_RING_CAPACITY : 0;
    g_control->traceConfig.p1Action = SokuRLBridge::TRACE_ANY;
    g_control->traceConfig.p2Action = SokuRLBridge::TRACE_ANY;
    g_control->traceConfig.objectAction = SokuRLBridge::TRACE_ANY;
    g_control->traceConfig.ownerFilter = SokuRLBridge::TRACE_ANY;
    g_control->traceConfig.subjectPointer = SokuRLBridge::TRACE_ANY;
    g_control->traceConfig.functionAddress = SokuRLBridge::TRACE_ANY;
    g_control->traceConfig.endFrame = SokuRLBridge::NO_FRAME;
    g_control->lastVerifiedFrame = SokuRLBridge::NO_FRAME;
    g_control->firstDivergentFrame = SokuRLBridge::NO_FRAME;
    g_control->connected = 1;
    if (g_nativeTracing) {
        wchar_t traceName[64]{};
        if (swprintf_s(traceName, SokuRLBridge::TRACE_MAPPING_NAME_FORMAT, GetCurrentProcessId()) < 0) {
            closeMapping();
            return false;
        }
        g_traceFileMapping = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE,
            0, sizeof(SokuRLBridge::TraceMapping), traceName);
        if (g_traceFileMapping)
            g_traceMapping = static_cast<SokuRLBridge::TraceMapping *>(MapViewOfFile(
                g_traceFileMapping, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(SokuRLBridge::TraceMapping)));
        if (!g_traceMapping) {
            closeMapping();
            return false;
        }
        std::memset(g_traceMapping, 0, sizeof(*g_traceMapping));
    }
    return true;
}

void closeMapping()
{
    if (g_humanStatus) UnmapViewOfFile(g_humanStatus);
    if (g_humanMappingHandle) CloseHandle(g_humanMappingHandle);
    g_humanStatus = nullptr;
    g_humanMappingHandle = nullptr;
    SokuRLBridge::closeRealtime();
    SokuRLBridge::closeCompact();
    if (g_profile)
        UnmapViewOfFile(g_profile);
    if (g_profileHandle)
        CloseHandle(g_profileHandle);
    g_profile = nullptr;
    g_profileHandle = nullptr;
    SokuRLBridge::closeImageCapture();
    SokuRLBridge::closeCombatCapture();
    if (g_traceMapping)
        UnmapViewOfFile(g_traceMapping);
    if (g_traceFileMapping)
        CloseHandle(g_traceFileMapping);
    g_traceMapping = nullptr;
    g_traceFileMapping = nullptr;
    if (g_control)
        store32(&g_control->connected, 0);
    if (g_mapping)
        UnmapViewOfFile(g_mapping);
    if (g_fileMapping)
        CloseHandle(g_fileMapping);
    g_mapping = nullptr;
    g_control = nullptr;
    g_fileMapping = nullptr;
}

bool installHooks()
{
    if (!SokuRLBridge::installFreshReset() || !SokuRLBridge::installResetTiming())
        return false;
    g_control->traceReserved = (SokuRLBridge::freshResetEnabled() ? 1U : 0U) |
        (g_originalReplayRecording ? 2U : 0U);
    DWORD textProtection = 0;
    if (!VirtualProtect(reinterpret_cast<void *>(TEXT_SECTION_OFFSET), TEXT_SECTION_SIZE,
            PAGE_EXECUTE_WRITECOPY, &textProtection))
        return false;
    g_originalSetInputs = SokuLib::union_cast<SetInputsMethod>(
        SokuLib::TamperNearJmpOpr(KEYMAP_SET_INPUTS_HOOK, keymapManagerSetInputs));
    const bool combatInstalled = SokuRLBridge::installCombatCapture();
    const bool headlessHookInstalled = installHeadlessRenderHook();
    const bool unlimitedHookInstalled = installUnlimitedPacingHook();
    DWORD ignored = 0;
    VirtualProtect(reinterpret_cast<void *>(TEXT_SECTION_OFFSET), TEXT_SECTION_SIZE,
        textProtection, &ignored);

    DWORD rdataProtection = 0;
    if (!VirtualProtect(reinterpret_cast<void *>(RDATA_SECTION_OFFSET), RDATA_SECTION_SIZE,
            PAGE_EXECUTE_WRITECOPY, &rdataProtection))
        return false;
    g_originalBattleManagerProcess = SokuLib::TamperDword(
        &SokuLib::VTable_BattleManager.onProcess, battleManagerOnProcess);
    g_originalSelectProcess = SokuLib::TamperDword(
        &SokuLib::VTable_Select.onProcess, selectOnProcess);
    g_originalTitleProcess = SokuLib::TamperDword(
        &SokuLib::VTable_Title.onProcess, titleOnProcess);
    const bool resetBarrierInstalled = SokuRLBridge::installSceneResetBarrier();
    if (g_captureImages)
        g_originalBattleRender = SokuLib::TamperDword(
            &SokuLib::VTable_Battle.onRender, battleOnRender);
    g_originalBattleProcess = SokuLib::TamperDword(
        &SokuLib::VTable_Battle.onProcess, battleOnProcess);
    const bool nativeTraceHooksInstalled = !(g_nativeTracing || SokuRLBridge::combatCaptureEnabled()) || SokuRLBridge::installNativeTraceHooks(
        g_mapping, &g_currentFrame, pushTraceEvent);
    VirtualProtect(reinterpret_cast<void *>(RDATA_SECTION_OFFSET), RDATA_SECTION_SIZE,
        rdataProtection, &ignored);
    FlushInstructionCache(GetCurrentProcess(), nullptr, 0);
    return combatInstalled && g_originalSetInputs && headlessHookInstalled && unlimitedHookInstalled &&
        g_originalBattleManagerProcess && g_originalSelectProcess && g_originalTitleProcess &&
        (!g_captureImages || g_originalBattleRender) &&
        g_originalBattleProcess && resetBarrierInstalled && nativeTraceHooksInstalled;
}
}

extern "C" __declspec(dllexport) bool CheckVersion(const BYTE hash[16])
{
    return std::memcmp(hash, SokuLib::targetHash, sizeof(SokuLib::targetHash)) == 0;
}

extern "C" __declspec(dllexport) bool Initialize(HMODULE, HMODULE)
{
    static_assert(sizeof(void *) == 4, "SokuRLBridge must be built for Win32/x86");
    g_history.reserve(SokuRLBridge::INPUT_HISTORY_CAPACITY);
    g_nativeTracing = environmentValue(L"SOKURL_NATIVE_TRACE", 0) == 1;
    g_nativeInputCounters = environmentValue(L"SOKURL_NATIVE_INPUT_COUNTERS",0)==1;
    g_branchContinuation = environmentValue(L"SOKURL_BRANCH_CONTINUATION",0)==1;
    g_originalReplayRecording = environmentValue(L"SOKURL_ORIGINAL_REPLAY_RECORDING",0)==1;
    const auto compactCapacity = environmentValue(L"SOKURL_COMPACT_OBSERVATION", 0);
    if (compactCapacity && !SokuRLBridge::initializeCompact(compactCapacity))
        return false;
    g_compactFast = compactCapacity && environmentValue(L"SOKURL_COMPACT_FAST", 0) == 1;
    g_humanMatch = environmentValue(L"SOKURL_HUMAN_MATCH", 0) == 1;
    g_trainingMatch = environmentValue(L"SOKURL_TRAINING_BO3", 0) == 1;
    if (g_humanMatch && g_trainingMatch) return false;
    g_humanAiSeat = environmentValue(L"SOKURL_HUMAN_AI_SEAT", 0);
    if (g_humanMatch && g_humanAiSeat > 1) return false;
    if (!createMapping())
        return false;
    if (!createHumanMapping()) {
        closeMapping();
        return false;
    }
    g_headlessRender = environmentValue(L"SOKURL_HEADLESS_RENDER", 0) == 1;
    if (environmentValue(L"SOKURL_MUTE_AUDIO", g_headlessRender ? 1U : 0U) == 1 &&
        !SokuRLBridge::installAudioMute()) {
        closeMapping();
        return false;
    }
    const auto captureMode = environmentValue(L"SOKURL_CAPTURE_IMAGES", 0);
    g_captureImages = captureMode != 0;
    g_captureStateOnly = captureMode == 2;
    if (g_captureImages) {
        // Images require the original renderer, even when the window is unattended.
        g_headlessRender = g_captureStateOnly && !g_humanMatch;
        if (!SokuRLBridge::initializeImageCapture(captureMode == 1)) {
            closeMapping();
            return false;
        }
    }
    g_unlimitedPacing = environmentValue(L"SOKURL_UNLIMITED_PACING", 0) == 1;
    g_idleWait = environmentValue(L"SOKURL_IDLE_WAIT", 0) == 1;
    wchar_t providerPath[32768]{};
    if (GetEnvironmentVariableW(L"SOKURL_FAST_RESET_PROVIDER", providerPath, 32768)) {
        g_resetProvider = LoadLibraryW(providerPath);
        auto initialize = g_resetProvider ? reinterpret_cast<ResetProviderFunction>(
            GetProcAddress(g_resetProvider, "SokuRL_ResetInitialize")) : nullptr;
        g_resetCapture = g_resetProvider ? reinterpret_cast<ResetProviderFunction>(
            GetProcAddress(g_resetProvider, "SokuRL_ResetCapture")) : nullptr;
        g_resetRestore = g_resetProvider ? reinterpret_cast<ResetProviderFunction>(
            GetProcAddress(g_resetProvider, "SokuRL_ResetRestore")) : nullptr;
        g_resetRelease = g_resetProvider ? reinterpret_cast<ResetProviderFunction>(
            GetProcAddress(g_resetProvider, "SokuRL_ResetRelease")) : nullptr;
        g_resetAudit = g_resetProvider ? reinterpret_cast<ResetProviderFunction>(
            GetProcAddress(g_resetProvider, "SokuRL_ResetAudit")) : nullptr;
        if (!initialize || !g_resetCapture || !g_resetRestore || !g_resetRelease || !g_resetAudit || !initialize()) {
            closeMapping();
            return false;
        }
    }
    if (environmentValue(L"SOKURL_PROFILE_STAGES", 0) == 1) {
        wchar_t name[96];
        swprintf_s(name, L"Local\\SokuRLBridgePerf_%lu", GetCurrentProcessId());
        g_profileHandle = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr,
            PAGE_READWRITE, 0, sizeof(StageProfile), name);
        if (g_profileHandle)
            g_profile = static_cast<StageProfile *>(MapViewOfFile(g_profileHandle,
                FILE_MAP_ALL_ACCESS, 0, 0, sizeof(StageProfile)));
        if (!g_profile) {
            closeMapping();
            return false;
        }
        *g_profile = {};
        LARGE_INTEGER frequency;
        QueryPerformanceFrequency(&frequency);
        g_profile->frequency = frequency.QuadPart;
    }
    g_cardsDisabled = environmentValue(L"SOKURL_CARDS_DISABLED", 0) == 1;
    g_vsBootstrapArmed = environmentValue(L"SOKURL_VS_BOOTSTRAP", 0) == 1;
    g_nativeCpu = environmentValue(L"SOKURL_NATIVE_CPU", 0) == 1;
    const bool scopedCpuFreshReset = environmentValue(L"SOKURL_NATIVE_CPU_FRESH_RESET", 0) == 1 &&
        g_vsBootstrapArmed && g_cardsDisabled &&
        environmentValue(L"SOKURL_VS_P1_CHARACTER", 0xFFFFFFFFU) == 1 &&
        environmentValue(L"SOKURL_VS_P2_CHARACTER", 0xFFFFFFFFU) == 0;
    if (g_nativeCpu && (g_originalReplayRecording ||
        (environmentValue(L"SOKURL_FRESH_RESET", 0) == 1 && !scopedCpuFreshReset))) {
        // CPU reuse requires explicit scoped parity validation; recording stays disabled.
        closeMapping();
        return false;
    }
    if (g_vsBootstrapArmed) {
        g_vsP1Character = environmentValue(L"SOKURL_VS_P1_CHARACTER", 1);
        g_vsP2Character = environmentValue(L"SOKURL_VS_P2_CHARACTER", 0);
        g_vsP1Palette = environmentValue(L"SOKURL_VS_P1_PALETTE", 0);
        g_vsP2Palette = environmentValue(L"SOKURL_VS_P2_PALETTE", 0);
        g_vsP1Deck = environmentValue(L"SOKURL_VS_P1_DECK", 0);
        g_vsP2Deck = environmentValue(L"SOKURL_VS_P2_DECK", 0);
        g_vsStage = environmentValue(L"SOKURL_VS_STAGE", 0);
        g_vsMusic = environmentValue(L"SOKURL_VS_MUSIC", 0);
        g_vsPauseAtStart = environmentValue(L"SOKURL_VS_PAUSE_AT_START", 0) == 1;
        const auto seed = environmentValue(L"SOKURL_VS_SEED", 0xFFFFFFFFU);
        g_vsSeedRequested = seed != 0xFFFFFFFFU;
        g_vsSeed = seed;
    }
    const auto *commandLine = GetCommandLineW();
    if (commandLine && wcsstr(commandLine, L".rep")) {
        g_checkpointArmed = true;
        g_paused = true;
    }
    if (!installHooks()) {
        closeMapping();
        return false;
    }
    return true;
}

BOOL APIENTRY DllMain(HMODULE, DWORD reason, LPVOID)
{
    if (reason == DLL_PROCESS_DETACH)
        closeMapping();
    return TRUE;
}
