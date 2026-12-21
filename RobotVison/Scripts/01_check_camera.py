from vision_common import discover,device_info,new_run,write_json

def main():
    v,infos=discover()
    result={'sdk_version':v.GetVersionString(),'cameras':[device_info(i) for i in infos]}
    out=new_run('device_check'); write_json(out/'devices.json',result)
    print(result); print('Saved:',out)
    if not infos: print('No camera discovered; SDK works but hardware connection is not verified.')

if __name__=='__main__': main()
