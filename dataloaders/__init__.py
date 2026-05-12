from .dataloader import *
from .processes import *
loader_dict = {
    'db1': get_dataloader_db1,
    'self': get_dataloader_self,
    'db2': get_dataloader_db2,
    'db5': get_dataloader_db5,
    'db1stim': get_stim_db1,
    'db2stim': get_stim_db2,
    'db5stim': get_stim_db5,
}
