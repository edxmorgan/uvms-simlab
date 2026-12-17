"""Controller editor: the backend owns validation, command ownership and gain updates."""
import argparse
import json
import math
import time
import tkinter as tk
from tkinter import filedialog, ttk

import rclpy
from rclpy.utilities import remove_ros_args
from rclpy.executors import ExternalShutdownException
import yaml
from simlab.srv import ControllerConfiguration
from simlab.controller_profiles import read_profile, write_profile


def gain_values(parameters, schema, component):
    return {name: parameters[name] for name, spec in schema.items()
            if spec['component'] == component}


class WeightGrid(ttk.Frame):
    """Labelled cells; preserve the controller's block order and column shape."""
    def __init__(self, parent, values, spec):
        super().__init__(parent)
        self.column_vector = bool(values and isinstance(values[0], list))
        flat = [row[0] for row in values] if self.column_vector else values
        axes, groups = spec['axes'], spec['groups']
        if len(flat) != len(axes) * len(groups) or (
                self.column_vector and any(len(row) != 1 for row in values)):
            raise ValueError('Weight layout does not match the declared axes and groups')
        self.cells = {}
        for column, label in enumerate(groups, 1):
            ttk.Label(self, text=label).grid(row=0, column=column, padx=4, pady=3)
        for row, axis in enumerate(axes):
            ttk.Label(self, text=axis).grid(row=row+1, column=0, padx=4, sticky='w')
            for group in range(len(groups)):
                index = group * len(axes) + row
                cell = ttk.Entry(self, width=11)
                cell.insert(0, str(flat[index]))
                cell.grid(row=row+1, column=group+1, padx=4, pady=3)
                self.cells[index] = (cell, f'{axis} / {groups[group]}')

    def get(self):
        values = []
        for index in range(len(self.cells)):
            cell, label = self.cells[index]
            try:
                value = float(cell.get())
            except ValueError:
                raise ValueError(f'{label}: enter a number') from None
            if not math.isfinite(value):
                raise ValueError(f'{label}: enter a finite number')
            values.append([value] if self.column_vector else value)
        return json.dumps(values)

    def configure(self, cnf=None, **kwargs):
        state = kwargs.pop('state', None)
        if state is not None:
            for cell, _ in self.cells.values():
                cell.configure(state=state)
        if cnf is not None or kwargs:
            return super().configure(cnf, **kwargs)


class ControllerTuningPanel:
    def __init__(self, root, node, robot_index=0):
        self.root, self.node = root, node
        self.closed = False
        self.initial_index = robot_index
        self.client = node.create_client(ControllerConfiguration, '/backend/controller_configuration')
        self.pending = None
        self.robots = []
        self.snapshot = None
        self.undo = {}
        self.entries = {}
        self.root.title('Controller tuning')
        self.root.geometry('750x620')
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        box = ttk.Frame(root, padding=16)
        box.pack(fill='both', expand=True)
        ttk.Label(box, text='Controller tuning', font=('', 17, 'bold')).pack(anchor='w')
        ttk.Label(box, text='Edit parameters and Apply while running. Rejected edits reload effective values.').pack(anchor='w', pady=(3, 12))
        selectors = ttk.Frame(box)
        selectors.pack(fill='x')
        ttk.Label(selectors, text='Robot').pack(side='left')
        self.robot = ttk.Combobox(selectors, state='readonly', width=24)
        self.robot.pack(side='left', padx=(8, 18))
        self.robot.bind('<<ComboboxSelected>>', lambda event: self.select_robot())
        self.controller = ttk.Combobox(selectors, state='readonly', width=12)
        self.controller.pack(side='left', padx=8)
        self.controller.bind('<<ComboboxSelected>>', lambda event: self.refresh())
        self.component = ttk.Combobox(selectors, values=['arm', 'vehicle'], state='readonly', width=12)
        self.component.set('arm')
        self.component.pack(side='left')
        self.component.bind('<<ComboboxSelected>>', lambda event: self.refresh())
        self.grid = ttk.Frame(box)
        self.grid.pack(fill='x', pady=14)
        buttons = ttk.Frame(box)
        buttons.pack(fill='x')
        self.buttons = []
        for label, command in [('Refresh', self.refresh), ('Apply', self.apply), ('Undo', self.restore),
                               ('Load YAML', self.load), ('Save applied', self.save)]:
            button = ttk.Button(buttons, text=label, command=lambda fn=command: self.run(fn))
            button.pack(side='left', padx=(0, 5))
            self.buttons.append(button)
        self.status = tk.StringVar(value='Waiting for the interactive controller…')
        ttk.Label(box, textvariable=self.status, wraplength=610).pack(anchor='w', pady=15)
        self.busy(True)
        self.root.after(20, self.tick)

    def run(self, fn):
        try:
            fn()
        except (ValueError, KeyError, TypeError, OSError, yaml.YAMLError) as error:
            self.status.set(str(error))

    def busy(self, value):
        for widget in (self.robot, self.component, self.controller):
            widget.configure(state='disabled' if value else 'readonly')
        for widget in self.buttons:
            widget.configure(state='disabled' if value else 'normal')
        for widget in self.entries.values():
            widget.configure(state='disabled' if value else 'normal')

    def selected(self):
        if self.robot.current() < 0:
            raise ValueError('No robot selected')
        return self.robots[self.robot.current()]

    def request(self, operation, callback, gains=None):
        if self.pending is not None:
            return
        if not self.client.service_is_ready():
            self.status.set('Controller unavailable. Reconnect and Refresh before applying gains.')
            return
        req = ControllerConfiguration.Request(controller_name=self.controller.get(), operation=operation)
        if operation != 'list':
            req.robot_index = self.selected()['index']
        if gains is not None:
            req.gains_json = json.dumps(gains, allow_nan=False)
        future = self.client.call_async(req)
        self.pending = (future, callback, time.monotonic(), operation)
        self.busy(True)
        self.status.set('Reading gains…' if operation == 'get' else 'Waiting for controller…')

    def tick(self):
        if self.closed:
            return
        if not rclpy.ok():
            self.close()
            return
        try:
            rclpy.spin_once(self.node, timeout_sec=0)
        except ExternalShutdownException:
            self.close()
            return
        if self.pending:
            future, callback, started, operation = self.pending
            if future.done():
                self.pending = None
                self.busy(False)
                try:
                    response = future.result()
                    if not response.success:
                        if operation == 'set_gains':
                            reason = response.message
                            def readback(snapshot):
                                self.show_snapshot(snapshot)
                                self.status.set(f'Apply failed: {reason}. Effective parameters reloaded. '
                                                + self.controller_status(snapshot))
                            self.request('get', readback)
                            if self.pending is None:
                                self.status.set(f'Apply failed: {reason}. Readback unavailable; '
                                                'Refresh before testing parameters.')
                            return self.root.after(20, self.tick)
                        raise ValueError(response.message)
                    callback(json.loads(response.configuration_json))
                except Exception as error:
                    self.status.set(str(error))
            elif time.monotonic() - started > 5:
                self.status.set('No reply yet. Waiting for this request; no duplicate update will be sent.')
        elif not self.robots and self.client.service_is_ready():
            self.request('list', self.discovered)
        self.root.after(20, self.tick)

    def discovered(self, data):
        self.robots = data['robots']
        self.robot.configure(values=[f"{r['index']}: {r['prefix']}" for r in self.robots])
        if not self.robots:
            self.status.set('No robots available')
            return
        index = next((i for i, r in enumerate(self.robots) if r['index'] == self.initial_index), 0)
        self.robot.current(index)
        self.select_robot()

    def select_robot(self):
        names = self.selected()['controllers']
        self.controller.configure(values=names)
        if not names:
            self.status.set('No controllers available')
            return
        if self.controller.get() not in names:
            self.controller.set(names[0])
        self.refresh()

    def refresh(self):
        self.snapshot = None
        self.request('get', self.show_snapshot)

    def show_snapshot(self, snapshot):
        if snapshot.get('controller') != self.controller.get():
            raise ValueError('Backend returned a different controller')
        self.snapshot = snapshot
        components = list(dict.fromkeys(spec['component'] for spec in snapshot['tuning_schema'].values()))
        self.component.configure(values=components)
        if self.component.get() not in components:
            self.component.set(components[0] if components else '')
        self.show_values(gain_values(snapshot['parameters'], snapshot['tuning_schema'], self.component.get()))
        self.status.set(snapshot.get('tuning', {}).get('reason') or self.controller_status(snapshot))
        self.busy(False)

    def controller_status(self, snapshot):
        selected = snapshot.get('tuning', {}).get('controllers', {}).get(self.component.get(), 'unknown')
        return (f'Selected {self.component.get()} controller: {selected}. '
                + ('Parameters take effect on the next calculation.' if selected == self.controller.get() else
                   f'These parameters affect {self.controller.get()} only; select it to test them.'))

    def show_values(self, gains):
        for widget in self.grid.winfo_children():
            widget.destroy()
        self.entries.clear()
        for row, (field, value) in enumerate(gains.items()):
            ttk.Label(self.grid, text=field).grid(row=row, column=0, padx=8, pady=3, sticky='w')
            spec = self.snapshot['tuning_schema'][field].get('editor')
            if spec:
                entry = WeightGrid(self.grid, value, spec)
            else:
                entry = ttk.Entry(self.grid, width=55)
                entry.insert(0, json.dumps(value))
            entry.grid(row=row, column=1, padx=8, pady=3, sticky='w')
            self.entries[field] = entry

    def proposed(self):
        if self.snapshot is None:
            raise ValueError('Refresh parameters before editing')
        if not self.entries:
            raise ValueError('This controller has no live-editable parameters')
        return {field: json.loads(entry.get()) for field, entry in self.entries.items()}

    def apply(self):
        self.update(self.proposed())

    def update(self, gains, undo=False):
        component = self.component.get()
        key = (self.selected()['index'], self.controller.get(), component)
        def read_before(snapshot):
            previous = gain_values(snapshot['parameters'], snapshot['tuning_schema'], component)
            def applied(result):
                if undo:
                    self.undo.pop(key, None)
                else:
                    self.undo[key] = previous
                self.show_snapshot(result)
                readback = gain_values(result['parameters'], result['tuning_schema'], component)
                if readback != gains:
                    raise ValueError('Backend readback differs from requested gains. Refresh before retrying.')
                self.status.set(('Restored and verified. ' if undo else 'Applied and verified. ')
                                + self.controller_status(result))
            self.request('set_gains', applied, gains)
        self.request('get', read_before)

    def restore(self):
        key = (self.selected()['index'], self.controller.get(), self.component.get())
        if key not in self.undo:
            raise ValueError('No previous applied gains for this robot/component')
        self.update(self.undo[key], undo=True)

    def load(self):
        if self.snapshot is None:
            raise ValueError('Refresh gains first')
        path = filedialog.askopenfilename(filetypes=[('YAML profiles', '*.yaml *.yml')])
        if path:
            values = read_profile(path, self.controller.get())
            if set(values) - set(self.snapshot['tuning_schema']):
                raise ValueError('Profile contains unsupported parameters')
            merged = dict(self.snapshot['parameters'], **values)
            self.show_values(gain_values(merged, self.snapshot['tuning_schema'], self.component.get()))
            self.status.set('Profile loaded into the editor. Click Apply to send these gains.')

    def save(self):
        robot = self.selected()
        path = filedialog.asksaveasfilename(defaultextension='.yaml',
                    initialfile=f"{robot['prefix']}{self.controller.get().lower()}.yaml",
                    filetypes=[('YAML profiles', '*.yaml')])
        if path:
            def received(snapshot):
                write_profile(path, self.controller.get(), {name: snapshot['parameters'][name]
                    for name in snapshot['tuning_schema']})
                self.status.set(f'Effective controller gains saved to {path}')
            self.request('get', received)

    def close(self):
        if not self.closed:
            self.closed = True
            self.root.destroy()


def main(args=None):
    parser = argparse.ArgumentParser(description='Tune controller parameters through the interactive backend')
    parser.add_argument('--robot-index', type=int, default=0)
    parsed = parser.parse_args(remove_ros_args(args=args)[1:])
    rclpy.init(args=args)
    node = rclpy.create_node('controller_tuning_panel')
    panel = None
    try:
        root = tk.Tk()
        panel = ControllerTuningPanel(root, node, parsed.robot_index)
        root.mainloop()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if panel is not None:
            panel.close()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
