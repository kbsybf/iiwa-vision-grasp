import argparse
from vision_common import connect,device_info,new_run,write_json,calibration

def main():
    p=argparse.ArgumentParser(); p.add_argument('--sn',default='207000120550'); a=p.parse_args()
    v,cam,info=connect(a.sn)
    try:
        result={'device':device_info(info),'sdk_version':v.GetVersionString(),'sensors':{}}
        for name in ['Depth','Texture','Left','Right']:
            sensor=getattr(v.SensorType,name)
            has,status=cam.HasSensor(sensor)
            if not status or not has:
                result['sensors'][name]={'available':False,'status':status.message()}; continue
            c,status=cam.GetFactoryCalibInfo(sensor)
            result['sensors'][name]=calibration(c) if status else {'error':status.message()}
        out=new_run('factory_calibration'); write_json(out/'factory_calibration.json',result)
        print('Saved:',out)
    finally: cam.Disconnect()

if __name__=='__main__': main()
