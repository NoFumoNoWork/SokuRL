"""Read an explicit local human-play configuration without RL dependencies."""
from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class MatchConfig:
    checkpoint: Path
    environment: Path
    ai_seat: int
    human_character: int
    seed: int
    sample: bool
    cards_disabled: bool = False

    def arguments(self):
        result=['--checkpoint',str(self.checkpoint),'--environment',str(self.environment),
                '--ai-seat',str(self.ai_seat),'--human-character',str(self.human_character),
                '--seed',str(self.seed)]
        result.append('--cards-disabled' if self.cards_disabled else '--no-cards-disabled')
        if self.sample:result.append('--sample')
        return result


def load_match_config(path):
    path=Path(path).resolve(strict=True)
    with path.open('rb') as stream:data=tomllib.load(stream)
    if set(data)-{'model','game'}:raise ValueError('Only [model] and [game] configuration sections are supported')
    model=data.get('model')
    if not isinstance(model,dict):raise ValueError('[model] checkpoint and seat must be explicitly configured')
    if set(model)-{'checkpoint','environment','seat','sample'}:raise ValueError('Unknown [model] setting')
    if model.get('seat') not in ('P1','P2'):raise ValueError('model.seat must explicitly be "P1" or "P2"')
    def local_file(value,label):
        if not isinstance(value,str) or not value.strip():raise ValueError(label+' must be a nonempty path')
        target=Path(value)
        if not target.is_absolute():target=path.parent/target
        target=target.resolve(strict=True)
        if not target.is_file():raise ValueError(label+' must be a file')
        return target
    checkpoint=local_file(model.get('checkpoint'),'model.checkpoint')
    if checkpoint.suffix.lower()!='.zip':raise ValueError('Current PPO checkpoint must be a .zip file')
    env=model.get('environment',str(checkpoint.parent/'environment.yaml'))
    environment=local_file(env,'model.environment')
    sample=model.get('sample',False)
    if type(sample) is not bool:raise ValueError('model.sample must be true or false')
    game=data.get('game',{})
    if not isinstance(game,dict) or set(game)-{'human_character','seed','disable_cards'}:raise ValueError('Unknown [game] setting')
    character,seed=game.get('human_character',1),game.get('seed',20261109)
    if type(character) is not int or not 0<=character<20:raise ValueError('game.human_character must be an integer in 0..19')
    if type(seed) is not int or not 0<=seed<0xFFFFFFFF:raise ValueError('game.seed must be an integer in 0..4294967294')
    cards=game.get('disable_cards',False)
    if type(cards) is not bool:raise ValueError('game.disable_cards must be true or false')
    return MatchConfig(checkpoint,environment,0 if model['seat']=='P1' else 1,character,seed,sample,cards)
