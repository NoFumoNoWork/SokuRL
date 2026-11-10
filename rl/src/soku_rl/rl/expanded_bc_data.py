"""Explicit admission of the verified 1600-game corpus; sealed shards never read."""
from collections import Counter
from pathlib import Path
from .settlement_labels import read_json, check_file
from .event_feature_store import game_episodes, CONTROL, SCHEMA
from .combat_branch_bc import branch_episode


class ExpandedData:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        summary = read_json(self.folder/'report.json')
        if (summary['status'] != 'PASS_ALL1600_MATERIALS' or
                (summary['games'], summary['train_games'], summary['validation_games'], summary['sealed_games']) != (1600,1449,74,77)):
            raise ValueError('Complete admitted1600 corpus required')
        dataset = self.folder/'all1600.json'
        report = read_json(self.folder/'features/report.json')
        check_file(dataset, report['dataset_sha256'])
        catalog = read_json(dataset)
        if catalog['status'] != 'PASS' or report['status'] != 'PASS_NATIVE_FEATURE_EXPORT' or report['schema'] != SCHEMA:
            raise ValueError('Invalid native feature acceptance')
        self.entries = {g['game_id']:g for g in catalog['games']}
        self.cases = {g['game_id']:g for g in report['cases']}
        if len(self.entries)!=1600 or len(self.cases)!=1600 or len(report['cases'])!=1600 or self.entries.keys()!=self.cases.keys():
            raise ValueError('Duplicate/missing source or features')
        if Counter(e['split'] for e in self.entries.values()) != Counter(train=1449,validation=74,test=77):
            raise ValueError('Changed whole-game partition')
        self.train=sorted(g for g,e in self.entries.items() if e['split']=='train')
        self.validation=sorted(g for g,e in self.entries.items() if e['split']=='validation')
        self.training_counts=summary['training_counts']
        for game in self.train+self.validation:
            entry,case=self.entries[game],self.cases[game]
            receipt=read_json(self.folder/'receipts'/(game+'.json'))
            if (receipt['feature']!=case or receipt['labels_sha256']!=entry['labels_sha256'] or
                    case['split']!=entry['split'] or case['frames']!=entry['game']['frames'] or
                    case['control_contract']!=CONTROL or case['native_parity'] not in (
                        'PASS_EVERY_FRAME_INCLUDING_KO', 'LIVE_PRE_INPUT_NATIVE_KO') or
                    case['input_consumption']!='PASS_EVERY_FRAME_BOTH_SEATS'):
                raise ValueError('Changed per-game source/parity receipt')

    def shard(self, game):
        self._development(game)
        entry=self.entries[game];path=Path(entry['labels'])
        if not path.is_absolute():path=self.folder/path
        check_file(path,entry['labels_sha256'])
        return read_json(path)

    def _development(self, game):
        if self.entries[game]['split']=='test':raise ValueError('Sealed game unavailable')

    def episodes(self, game):
        self._development(game)
        shard=self.shard(game)
        for episode in game_episodes(self.folder/'features',self.cases[game],self.folder,self.entries[game]):
            yield branch_episode(episode,shard)
