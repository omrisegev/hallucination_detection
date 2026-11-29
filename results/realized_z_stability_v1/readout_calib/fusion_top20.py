"""Omri 2026-11-29: Top20 (and Top5) readout for all 11 token channels vs Top10, method of record, paired bootstrap."""
import fusion_within as FW
FW.ARMS = {'top10': ['top10'] * 11, 'top20_all': ['top20'] * 11, 'top5_all': ['top5'] * 11}
FW.OUT = 'FUSION_TOP20.json'
if __name__ == '__main__':
    FW.main()
