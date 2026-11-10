from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from sokurl_platform.match_config import load_match_config
from sokurl_platform.human_match import ModelCharacterMismatch,require_marisa,show_character_warning


class MatchConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'with spaces 中文';self.root.mkdir()
        (self.root/'weights').mkdir()
        (self.root/'weights/final.zip').write_bytes(b'fixture')
        (self.root/'weights/environment.yaml').write_text('fixture')
        self.path=self.root/'config.toml'

    def write(self,text):
        self.path.write_text(text,encoding='utf-8');return load_match_config(self.path)

    def test_explicit_seat_and_relative_files(self):
        c=self.write("[model]\ncheckpoint='weights/final.zip'\nseat='P2'\n[game]\nhuman_character=16\n")
        self.assertEqual(c.ai_seat,1);self.assertEqual(c.human_character,16)
        self.assertEqual(c.environment,self.root/'weights/environment.yaml')
        self.assertEqual(c.arguments()[c.arguments().index('--ai-seat')+1],'1')
        self.assertFalse(c.sample)

    def test_card_toggle_is_explicit_boolean_and_forwarded(self):
        for value,expected in [('true','--cards-disabled'),('false','--no-cards-disabled')]:
            c=self.write("[model]\ncheckpoint='weights/final.zip'\nseat='P1'\n[game]\ndisable_cards="+value+"\n")
            self.assertIn(expected,c.arguments())
        for value in ["'false'",'0','1']:
            with self.assertRaises(ValueError):self.write("[model]\ncheckpoint='weights/final.zip'\nseat='P1'\n[game]\ndisable_cards="+value+"\n")

    def test_requires_explicit_model_seat(self):
        for seat in ['',"seat=1\n","seat='p1'\n","seat='P3'\n"]:
            with self.assertRaises(ValueError):self.write("[model]\ncheckpoint='weights/final.zip'\n"+seat)

    def test_sampling_and_named_environment(self):
        c=self.write("[model]\ncheckpoint='weights/final.zip'\nenvironment='weights/environment.yaml'\nseat='P1'\nsample=true\n")
        self.assertEqual(c.ai_seat,0);self.assertIn('--sample',c.arguments())

    def test_rejects_typos_and_wrong_types(self):
        for extra in ["sampl=true\n","sample='false'\n","[game]\nhuman_character=true\n","[game]\nseed=-1\n","[runtime]\nvalue=1\n"]:
            with self.assertRaises(ValueError):self.write("[model]\ncheckpoint='weights/final.zip'\nseat='P1'\n"+extra)

    def test_rejects_missing_checkpoint(self):
        with self.assertRaises(OSError):self.write("[model]\ncheckpoint='missing.zip'\nseat='P1'\n")


class CharacterWarningTests(unittest.TestCase):
    def raw(self,p1,p2):return SimpleNamespace(p1=SimpleNamespace(characterId=p1),p2=SimpleNamespace(characterId=p2))

    def test_checks_the_configured_model_seat(self):
        require_marisa(self.raw(1,0),0)
        require_marisa(self.raw(16,1),1)
        with self.assertRaises(ModelCharacterMismatch) as found:require_marisa(self.raw(1,0),1)
        self.assertEqual(found.exception.actual,0);self.assertEqual(found.exception.seat,1)
        self.assertIn('P2',str(found.exception));self.assertIn('魔理沙',str(found.exception))

    def test_warning_is_unicode_windows_modal(self):
        class Message:
            def __call__(self,owner,text,title,flags):
                self.text,self.title,self.flags=text,title,flags
                return 1
        message=Message()
        with patch('ctypes.WinDLL',return_value=SimpleNamespace(MessageBoxW=message)):
            self.assertEqual(show_character_warning(ModelCharacterMismatch(0,0)),1)
        self.assertIn('P1',message.text);self.assertIn('角色配置警告',message.title)
        self.assertEqual(message.flags&0x30,0x30)


if __name__=='__main__':unittest.main()
