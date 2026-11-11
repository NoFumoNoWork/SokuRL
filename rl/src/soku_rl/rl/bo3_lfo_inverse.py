"""Infer card commands from continuous Marisa observations, without teacher input."""

from .card_use_accounting import CardUseAccounting


def _hand(player):
    cards = player['cards']
    return tuple(zip(cards[::2], cards[1::2], strict=True))


def infer_card_events(observations):
    """Find one-frame effects of card commands; caller checks the decision grid.

    Input rows use the native observation export, with no keys or future deck.
    A transition at t+1 supplies a candidate for the observation at t. Delayed
    effects and indistinguishable rotations produce no candidate. The timing
    assumption must be checked against separately held native input evidence.
    """
    tracker = CardUseAccounting(student_seat=0, segment=1)
    previous = None
    candidates = []
    for row in observations:
        if set(row) - {'segment'} != {'frame', 'round', 'scores', 'world', 'players'} or any(
            'keys' in player or 'deck' in player for player in row['players']
        ):
            raise ValueError('Expected observation-only native rows')
        frame, players = row['frame'], row['players']
        if frame != (0 if previous is None else previous['frame'] + 1):
            raise ValueError('Expected one continuous match from native frame zero')
        if previous is not None and row.get('segment') != previous.get('segment'):
            raise ValueError('Native segment changed inside the observation sequence')
        before = len(tracker.records)
        tracker.observe(frame, players, complete=True)
        if previous is not None and row['round'] == previous['round'] and row['scores'] == previous['scores']:
            uses = {event['seat']: event for event in tracker.records[before:]}
            for seat, (old, new) in enumerate(zip(previous['players'], players, strict=True)):
                if old['char'] != 1 or new['char'] != 1:
                    continue
                old_hand, new_hand = _hand(old), _hand(new)
                occupied = sum(card >= 0 for card, _ in old_hand)
                selected, cost = old_hand[0]
                event = uses.get(seat)
                if event and selected == event['card_id'] and 0 < cost <= occupied:
                    candidates.append(dict(frame=frame-1, seat=seat, action=64,
                                           card_id=selected, kind=event['kind']))
                elif occupied >= 2 and old_hand[0] != old_hand[1]:
                    rotated = old_hand[1:occupied] + old_hand[:1] + old_hand[occupied:]
                    if new_hand == rotated:
                        candidates.append(dict(frame=frame-1, seat=seat, action=63,
                                               card_id=new_hand[0][0], kind='selection'))
        previous = row
    return candidates


def audit_card_events(candidates, audit_rows):
    """Audit timing only. The result is a report, never a source of labels."""
    truth = set()
    held = [(False, False), (False, False)]
    for expected, row in enumerate(audit_rows):
        if row['frame'] != expected or row['source'] != 'audit_only_not_lfo':
            raise ValueError('Expected continuous separately marked native input audit')
        for seat, keys in enumerate(row['keys']):
            pressed = tuple(bool(x) for x in keys[6:8])
            for index, is_pressed in enumerate(pressed):
                if is_pressed and not held[seat][index] and not pressed[1-index]:
                    truth.add((expected, seat, 63+index))
            held[seat] = pressed
    result = {}
    for action in (63, 64):
        keys = {(row['frame'], row['seat'], action) for row in candidates if row['action'] == action}
        edges = {item for item in truth if item[2] == action}
        matches = keys & edges
        result[str(action)] = dict(candidates=len(keys), audited_matches=len(matches),
                                   all_input_edges=len(edges),
                                   on_grid_candidates=sum(frame % 4 == 0 for frame, _, _ in keys),
                                   on_grid_matches=sum(frame % 4 == 0 for frame, _, _ in matches))
    return result
