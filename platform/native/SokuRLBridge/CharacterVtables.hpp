#pragma once
#include <cstddef>
#include <cstdint>

namespace SokuRLBridge {
// Original TH123 1.10a, character-ID order (not address order).
// SokuDev/SokuLib edccccd77f8017be1ea4521c1cf8baad9363d1b5:
// src/Player.cpp _vtable_info, src/GameObject.cpp _vtable_info,
// src/GameObject.hpp GameObjectList_* aliases. No mod characters or Namazu.
struct CharacterVtables {
    std::uint32_t player, object, objectList;
};
constexpr CharacterVtables CHARACTER_VTABLES[] = {
    {0x0085BF4C, 0x0085BEBC, 0x0085BF1C}, // Reimu
    {0x0085C37C, 0x0085C2EC, 0x0085C34C}, // Marisa
    {0x0085C704, 0x0085C674, 0x0085C6D4}, // Sakuya
    {0x0085C9F4, 0x0085C964, 0x0085C9C4}, // Alice
    {0x0085CD2C, 0x0085CC9C, 0x0085CCFC}, // Patchouli
    {0x0085CFDC, 0x0085CF4C, 0x0085CFAC}, // Youmu
    {0x0085D284, 0x0085D1F4, 0x0085D254}, // Remilia
    {0x0085D524, 0x0085D494, 0x0085D4F4}, // Yuyuko
    {0x0085D7BC, 0x0085D72C, 0x0085D78C}, // Yukari
    {0x0085DA84, 0x0085D9F4, 0x0085DA54}, // Suika
    {0x0085DD5C, 0x0085DCCC, 0x0085DD2C}, // Reisen/Udonge
    {0x0085E23C, 0x0085E1AC, 0x0085E20C}, // Aya
    {0x0085DFAC, 0x0085DF1C, 0x0085DF7C}, // Komachi
    {0x0085E4A4, 0x0085E414, 0x0085E474}, // Iku
    {0x0085E71C, 0x0085E68C, 0x0085E6EC}, // Tenshi
    {0x0085EFEC, 0x0085EF5C, 0x0085EFBC}, // Sanae
    {0x0085EAB4, 0x0085EA24, 0x0085EA84}, // Cirno
    {0x0085ED3C, 0x0085ECAC, 0x0085ED0C}, // Meiling
    {0x0085F49C, 0x0085F55C, 0x0085F5BC}, // Utsuho: object table is ABOVE player
    {0x0085F2BC, 0x0085F22C, 0x0085F28C}, // Suwako
};
constexpr std::size_t ORIGINAL_CHARACTER_COUNT =
    sizeof(CHARACTER_VTABLES) / sizeof(CHARACTER_VTABLES[0]);
static_assert(ORIGINAL_CHARACTER_COUNT == 20, "Original roster only");
}
