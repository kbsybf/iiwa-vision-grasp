"""Windows-to-WSL launcher for visual GraspNet candidates only."""
import json
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parents[1]


def wsl_path(value):
    path = PureWindowsPath(str(value))
    if not path.is_absolute() or len(path.drive) != 2 or path.drive[1] != ':':
        raise ValueError('Expected an absolute Windows drive path: ' + str(value))
    return '/mnt/' + path.drive[0].lower() + '/' + '/'.join(path.parts[1:])


def command(output, frame=None, mask=None, scale=None, official_demo=False):
    config_path = ROOT/'Config/graspnet_runtime.json'
    if not config_path.exists():
        raise RuntimeError('GraspNet setup required. See README_FIRST.md.')
    config = json.loads(config_path.read_text(encoding='utf-8-sig'))
    python = config['python_wsl']
    library = str(Path(python).parent.parent).replace('\\', '/') + '/lib'
    args = ['wsl.exe', '-d', config['distribution'], '--', 'env',
            'LD_LIBRARY_PATH=/usr/lib/wsl/lib:' + library,
            'PYTHONUNBUFFERED=1', python, wsl_path(ROOT/'Scripts/graspnet_offline.py'),
            '--output', wsl_path(output), '--checkpoint', wsl_path(ROOT/Path(config['checkpoint']))]
    if official_demo:
        args += ['--official-demo']
    else:
        if frame is None or mask is None or scale is None:
            raise ValueError('Aligned frame, target mask and verified depth scale are required')
        args += ['--frame', wsl_path(frame), '--mask', wsl_path(mask),
                 '--depth-scale-m', str(scale), '--confirm-depth-geometry']
    return args


def describe(report, folder, index=0):
    lines = ['GraspNet: ' + report.get('status', 'unknown'),
             '坐标系：相机光学坐标系；长度单位：毫米',
             '网络抓取候选数量：' + str(report.get('filtered_candidates', 0))]
    candidates = report.get('candidates') or []
    if candidates:
        c = candidates[index]
        lines += [('最高评分候选' if index==0 else '当前候选 #'+str(index+1))+'（尚未物理验证）：',
                  'XYZ (mm): ' + str([round(x, 2) for x in c['camera_mm']]),
                  '夹爪宽度 (mm): %.2f；评分: %.4f' % (c['width_mm'], c['score']),
                  'R_camera_grasp（抓取坐标到相机坐标）：']
        lines += ['  ' + str([round(x, 5) for x in row]) for row in c['rotation_camera_grasp']]
    if report.get('reason'): lines += ['未生成候选的原因：' + report['reason']]
    lines += ['这是网络定义的抓取坐标原点，不是已标定TCP目标。',
              '通用夹爪碰撞筛选；实际夹爪、手眼与TCP尚未验证。',
              '权重来源：第三方镜像，未与官方文件核验一致性。',
              '未发送机械臂；executable=false', '结果：' + str(folder/'graspnet_report.json')]
    return '\n'.join(lines)
