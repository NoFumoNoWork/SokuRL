#include "FreshReset.hpp"
#include <Windows.h>
#include <Character.hpp>
#include <Tamper.hpp>
#include <UnionCast.hpp>
#include <VTables.hpp>
#include <CharacterManager.hpp>
#include <mutex>

namespace SokuRLBridge {
namespace {
using Create = void (__thiscall *)(void *, int, void *, int);
Create originalCreate = nullptr;
bool enabled = false;
thread_local bool reuseCharacters = false;
struct Settings {
    int character = -1;
    unsigned char side = 0, palette = 0, deck = 0;
    SokuLib::KeyManager **keys = nullptr;
};
Settings settings[2];
std::mutex settingsMutex;
Settings readSettings(const SokuLib::PlayerInfo &info)
{
    return {int(info.character), info.isRight, info.palette, info.deck, info.keyManager};
}
bool matches(const Settings &a, const Settings &b)
{
    return a.character == b.character && a.side == b.side && a.palette == b.palette &&
        a.deck == b.deck && a.keys == b.keys;
}
bool __cdecl prepareCreate(int index, void *info)
{
    if (reuseCharacters) return false;
    if (index >= 0 && index < 2) {
        std::lock_guard<std::mutex> lock(settingsMutex);
        settings[index] = readSettings(*static_cast<SokuLib::PlayerInfo *>(info));
    }
    return true;
}
// Preserve the original call site's stack and return address for construction.
// The only intentional alternative is the existing reuse path (ret 12).
__declspec(naked) void create()
{
    __asm {
        pushfd
        pushad
        mov eax, [esp + 40]
        mov edx, [esp + 44]
        push edx
        push eax
        call prepareCreate
        add esp, 8
        test al, al
        jz reused
        popad
        popfd
        jmp dword ptr [originalCreate]
    reused:
        popad
        popfd
        ret 12
    }
}
}

bool freshResetEnabled() { return enabled; }

bool installFreshReset()
{
    wchar_t value[8]{};
    enabled = GetEnvironmentVariableW(L"SOKURL_FRESH_RESET", value, 8) == 1 && value[0] == L'1';
    if (!enabled) return true;
    if (GetEnvironmentVariableW(L"SOKURL_RESET_TIMING_DIR", nullptr, 0)) return false;
    const DWORD sites[] = {0x4818D4, 0x4818E7};
    for (auto site : sites) {
        auto *code = reinterpret_cast<const unsigned char *>(site);
        if (*code != 0xE8 || site + 5 + *reinterpret_cast<const DWORD *>(code + 1) != 0x46EAD0)
            return false;
    }
    for (auto site : sites) {
        DWORD protection = 0;
        if (!VirtualProtect(reinterpret_cast<void *>(site), 5, PAGE_EXECUTE_WRITECOPY, &protection)) return false;
        originalCreate = reinterpret_cast<Create>(SokuLib::TamperNearCall(site, create));
        DWORD ignored = 0;
        VirtualProtect(reinterpret_cast<void *>(site), 5, protection, &ignored);
    }
    return FlushInstructionCache(GetCurrentProcess(), nullptr, 0) != FALSE;
}

static bool testedCharacter(unsigned character)
{
    // Original20-character cold/fresh state/RNG and readout parity verified.
    // Mod characters and Namazu require separate validation.
    return character < 20;
}

bool canStartFreshWorld(SokuLib::BattleManager *manager)
{
    std::lock_guard<std::mutex> lock(settingsMutex);
    return enabled && !reuseCharacters && manager &&
        testedCharacter(unsigned(SokuLib::leftPlayerInfo.character)) && testedCharacter(unsigned(SokuLib::rightPlayerInfo.character)) &&
        matches(settings[0], readSettings(SokuLib::leftPlayerInfo)) &&
        matches(settings[1], readSettings(SokuLib::rightPlayerInfo));
}

bool startFreshWorld(SokuLib::BattleManager *manager)
{
    if (!canStartFreshWorld(manager)) return false;
    (manager->*SokuLib::VTable_BattleManager.onExit)();
    // Constructor 46B891/46B897 initializes these counts to zero; the native
    // virtual reset does not clear them. Keep resource/box ownership intact.
    manager->leftCharacterManager.objectBase.hitBoxCount = 0;
    manager->leftCharacterManager.objectBase.hurtBoxCount = 0;
    manager->rightCharacterManager.objectBase.hitBoxCount = 0;
    manager->rightCharacterManager.objectBase.hurtBoxCount = 0;
    reuseCharacters = true;
    (manager->*SokuLib::VTable_BattleManager.onArenaStart)(&SokuLib::gameParams);
    reuseCharacters = false;
    return true;
}
}
