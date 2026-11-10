#pragma once

#include <Profile.hpp>
#include <SokuAddresses.hpp>
#include <cstddef>
#include <cstdint>

namespace SokuRLBridge {
inline SokuLib::Dequeue<unsigned short> &profileDeck(
    SokuLib::Profile &profile, std::uint32_t character, std::uint32_t deck)
{
    // TH123 1.10a: Profile::cards starts at 0x1AC, as documented in
    // SokuLib/Profile.hpp and the existing upstream ProfileDeck adapter.
    // The bundled declaration uses void*[0xC8] padding, putting the C++ member
    // at 0x3F4 instead. Do not use that member to read original game memory.
    constexpr std::size_t offset = 0x1AC;
    using Deck = SokuLib::Dequeue<unsigned short>;
    static_assert(sizeof(Deck) == 20, "Original x86 profile deck ABI required");
    static_assert(offset + 20 * 4 * sizeof(Deck) ==
        SokuLib::ADDR_PLAYER2_PROFILE - SokuLib::ADDR_PLAYER1_PROFILE,
        "All 80 decks must fit exactly inside the original profile stride");
    auto *decks = reinterpret_cast<Deck *>(reinterpret_cast<std::uintptr_t>(&profile) + offset);
    return decks[character * 4 + deck];
}
}
