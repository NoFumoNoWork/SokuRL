"""Pure data layout shared by the existing encoder and offline admission."""
SCHEMA = 'danger_patch_tokens_v1'
NUMERIC = ('x','y','xspeed','yspeed','hp','rei','rmax','rei_stop','hitstop','timestop',
           'rate','combo','dam','limit','speed_power','attack_power','defense_power','air','win_count','obj_n')
CATEGORIES = ('char','act','act_block','frame')
ARRAYS = (('cards',10),('skills',16),('special',28))
FIGHTER_WIDTH = len(NUMERIC)+len(CATEGORIES)+64+sum(n for _,n in ARRAYS)
SPECIAL_WIDTH = 14
HISTORY_WIDTH = 8*29+64
ACTION63_CHARACTER_INDEX = 8+len(NUMERIC)
ACTION63_CONTROL_INDEX = 8+2*FIGHTER_WIDTH+7
