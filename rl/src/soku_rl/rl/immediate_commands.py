"""Immediate command starts; occupied programs cannot be replaced."""
from soku_rl.policy.god.command_intents import intent_catalog
from soku_rl.rl.delayed_commands import decode
from soku_rl.rl.intent_commands import IntentController

CATALOG = intent_catalog()
CONTINUE = next(i for i,e in enumerate(CATALOG) if e['kind']=='continue')
RELEASE = next(i for i,e in enumerate(CATALOG) if e['kind']=='release')
HOLD_COMMANDS = tuple(i for i,e in enumerate(CATALOG) if e['kind'] in ('hold','source_hold'))


class ImmediateController(IntentController):
    def allows(self, action):
        command, delay = decode(int(action))
        if delay:
            return False
        if self.execution is None:
            return True
        return command==CONTINUE or (command==RELEASE and self.active in HOLD_COMMANDS)

    def select(self, action, state):
        if not self.allows(action):
            raise RuntimeError('blocked delayed/replacing command; policy and executor must agree')
        return super().select(decode(int(action))[0], state)
