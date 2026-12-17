"""Calibration quality and one active-model management panel."""
import argparse
from collections import deque
import json
import tkinter as tk
from tkinter import ttk,filedialog
import rclpy
from simlab.srv import BackendRobotCommand


def report_text(report):
    d=report.get('diagnostic',{});m=report.get('active_model',{})
    lines=['ACTIVE MODEL',f"Revision: {m.get('revision','—')}   Ready: {m.get('ready',False)}   Phase: {m.get('phase','—')}",
        f"Estimator: {m.get('state_estimator','—')}   Calibrated components: {m.get('calibrated',{})}",
        f"SHA256: {m.get('sha256','—')}",f"Source: {m.get('store_file','—')}",f"Update status: {m.get('error','')}",
        f"Validated results waiting to apply: {list(m.get('pending',{}))}",'','CALIBRATION QUALITY',
        f"Validated: {report.get('validated',d.get('retained_valid',False))}",
        f"Information rank: {d.get('information_rank','?')} / {d.get('information_dimensions','?')}",
        f"Validated-model normalized RMS: {d.get('retained_normalized_rms',d.get('retained_validation_error','not evaluated'))}",
        f"Candidate validation RMS: {d.get('validation_normalized_rms',d.get('validation_error','not evaluated'))}",
        'Normalized RMS <= 1 passes; -1 means not evaluated. Rank is not statistical confidence.',
        'Arm inertias and submerged W/B can have nonunique representatives.',
        'Calibration preserves your PID and uses kinematic Kalman; fitting uses sensor observations and actuator inputs.',
        '', 'PARAMETER                         UNIT                   ACTIVE          VALIDATED          CANDIDATE']
    names=report.get('parameter_names',[]);units=report.get('parameter_units',['']*len(names))
    retained=d.get('retained_parameters',[]);candidate=d.get('candidate_parameters',d.get('parameters',[]))
    active=m.get('parameters',{}).get(report.get('subsystem','vehicle'),[])
    for i,name in enumerate(names):
        def number(v,available=True):return f'{v[i]:.9g}' if available and i<len(v) else '—'
        lines.append(f'{name:33} {units[i]:16} {number(active):>16} {number(retained,d.get("retained_valid",False)):>18} {number(candidate):>18}')
    return '\n'.join(lines+['','FULL REPORT',json.dumps(report,indent=2,allow_nan=False)])


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--robot-index',type=int,default=0)
    args,ros_args=parser.parse_known_args();rclpy.init(args=ros_args)
    node=rclpy.create_node('model_calibration_results')
    client=node.create_client(BackendRobotCommand,'/backend/robot_command')
    root=tk.Tk();root.title('Model calibration — progress and active model');root.geometry('1200x800')
    status=tk.StringVar(value='Waiting for calibration service');action_status=tk.StringVar()
    ttk.Label(root,textvariable=status,wraplength=1160).pack(fill='x',padx=12,pady=8)
    toolbar=ttk.Frame(root);toolbar.pack(fill='x',padx=12)
    actions=deque();pending=[None,'status']
    def command(action,name='all'):actions.append((action,name))
    def import_reports():
        paths=filedialog.askopenfilenames(parent=root,title='Select validated calibration reports',filetypes=[('JSON reports','*.json')])
        if paths:command('import',json.dumps(list(paths)))
    def import_profile():
        path=filedialog.askopenfilename(parent=root,title='Select one controller/observer model profile',filetypes=[('JSON model','*.json')])
        if path:command('profile',path)
    for label,callback in (
        ('Apply validated models',lambda:command('apply')),('Use kinematic Kalman',lambda:command('kalman')),
        ('Use calibrated EKF',lambda:command('ekf')),('Import validated reports…',import_reports),
        ('Import model profile…',import_profile)):
        ttk.Button(toolbar,text=label,command=callback).pack(side='left',padx=3)
    ttk.Label(root,textvariable=action_status,wraplength=1160).pack(fill='x',padx=12,pady=4)
    progress=ttk.Progressbar(root,maximum=1.);progress.pack(fill='x',padx=12)
    frame=ttk.Frame(root);frame.pack(fill='both',expand=True,padx=12,pady=8)
    text=tk.Text(frame,wrap='none',font=('TkFixedFont',11))
    vertical=ttk.Scrollbar(frame,command=text.yview);horizontal=ttk.Scrollbar(frame,orient='horizontal',command=text.xview)
    text.configure(yscrollcommand=vertical.set,xscrollcommand=horizontal.set)
    vertical.pack(side='right',fill='y');horizontal.pack(side='bottom',fill='x');text.pack(fill='both',expand=True)
    def poll():
        if not rclpy.ok():root.destroy();return
        rclpy.spin_once(node,timeout_sec=0.)
        future,kind=pending
        if future is not None and future.done():
            pending[0]=None
            try:
                reply=future.result()
                if not reply.success:raise ValueError(reply.message)
                if kind!='status':action_status.set(reply.message)
                else:
                    report=json.loads(reply.message)
                    status.set(f"{report.get('robot','')} — {report['state']}: {report.get('detail','')}")
                    progress['value']=report.get('progress',0.)
                    view=text.yview();text.configure(state='normal');text.delete('1.0','end')
                    text.insert('1.0',report_text(report));text.yview_moveto(view[0]);text.configure(state='disabled')
            except Exception as error:action_status.set(str(error))
        if pending[0] is None and client.service_is_ready():
            action,name=actions.popleft() if actions else ('status','vehicle')
            pending[:]=[client.call_async(BackendRobotCommand.Request(robot_index=args.robot_index,
                         command='calibration_'+action,name=name)),action]
        root.after(200,poll)
    root.after(0,poll)
    try:root.mainloop()
    finally:
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()

if __name__=='__main__':main()
