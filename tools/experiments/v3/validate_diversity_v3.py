import argparse,json,sys
def main():
 p=argparse.ArgumentParser();p.add_argument('--statistics',required=True);a=p.parse_args(); rows=[json.loads(x) for x in open(a.statistics,encoding='utf8') if x.strip()]; bad=[r for r in rows if r['shortfall'] or r['selected_voxels']!=r['target_voxels']]
 if bad: print('V3 budget invariants failed',bad[:5]);return 1
 print(f'V3 budget invariants passed ({len(rows)} native-bin rows).')
if __name__=='__main__':sys.exit(main())
