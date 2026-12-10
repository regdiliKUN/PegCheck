"""Qt selection and background analysis of PegCheck Part objects."""
from pegcheck_i18n import _T
import tempfile
from datetime import datetime
from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets as W
from PySide6.QtCore import Qt

import pegcheck_core as core
import replay


class Job(QtCore.QThread):
    progress = QtCore.Signal(str)

    def __init__(self, operation, parent):
        super().__init__(parent)
        self.operation = operation
        self.result = None
        self.error = None

    def run(self):
        try:
            self.result = self.operation(self.progress.emit)
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"


class ReplayDialog(W.QDialog):
    def __init__(self, parent, files, settings, parts):
        super().__init__(parent)
        self.setWindowTitle(_T('装配路径回放 · PegCheck'))
        self.resize(730, 690)
        self.parts = parts
        self.job = None
        self.report = None
        self.root = W.QVBoxLayout(self)
        self.controls = W.QWidget()
        form = W.QFormLayout(self.controls)
        self.root.addWidget(self.controls)
        self.moving = W.QComboBox()
        self.moving.setAccessibleName(_T('移动件'))
        form.addRow(_T('移动件'), self.moving)
        self.fixed = W.QListWidget()
        self.fixed.setAccessibleName(_T('已装件集合'))
        form.addRow(_T('已装件（勾选）'), self.fixed)
        buttons = W.QHBoxLayout()
        for text, state in [(_T('全选已装件'), Qt.Checked), (_T('清除勾选'), Qt.Unchecked)]:
            button = W.QPushButton(text)
            button.clicked.connect(lambda _, s=state: self.select(s))
            buttons.addWidget(button)
        form.addRow("",buttons)
        is_bow = Path(files[0]) == replay.BOW
        axis = replay.AXIS if is_bow else [0,0,-1]
        axis_row = W.QHBoxLayout()
        self.axis = []
        for title,value in zip("XYZ",axis):
            axis_row.addWidget(W.QLabel(title))
            self.axis.append(self.number(title,value,-1e5,1e5,12))
            axis_row.addWidget(self.axis[-1])
        form.addRow(_T('插入方向'),axis_row)
        params = W.QHBoxLayout()
        self.travel = self.number(_T('行程'),32 if is_bow else 20,0.001,100000,3)
        self.step = self.number(_T('步长'),0.5,0.001,100000,3)
        self.tol = self.number(_T('交叠阈值'),0.02,0.000001,1e6,6)
        for label, control in [(_T('行程 mm'),self.travel),(_T('步长 mm'),self.step),(_T('阈值 mm³'),self.tol)]:
            params.addWidget(W.QLabel(label))
            params.addWidget(control)
        form.addRow(_T('检测参数'),params)
        self.folder = W.QLineEdit(str(Path(QtCore.QStandardPaths.writableLocation(
            QtCore.QStandardPaths.DocumentsLocation))/_T('PegCheck回放')))
        self.folder.setAccessibleName(_T('结果目录'))
        folder_row = W.QHBoxLayout()
        folder_row.addWidget(self.folder)
        browse = W.QPushButton(_T('浏览…'))
        browse.clicked.connect(self.browse)
        folder_row.addWidget(browse)
        form.addRow(_T('结果目录'),folder_row)
        self.status = W.QLabel()
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.root.addWidget(self.status)
        row = W.QHBoxLayout()
        self.root.addLayout(row)
        self.compute = W.QPushButton(_T('生成回放'))
        self.compute.setObjectName("primary")
        self.compute.clicked.connect(self.calculate)
        row.addWidget(self.compute)
        self.view = W.QPushButton(_T('打开回放'))
        self.view.setEnabled(False)
        self.view.clicked.connect(self.open_report)
        row.addWidget(self.view)
        self.close_btn = W.QPushButton(_T('返回 PegCheck'))
        self.close_btn.clicked.connect(self.accept)
        row.addWidget(self.close_btn)
        self.moving.currentIndexChanged.connect(self.exclude_moving)
        if parts:
            self.populate(parts)
        else:
            self.start(lambda progress: core.load_parts(files,settings,log=progress), self.populate)

    def number(self,label,value,low,high,decimals):
        box = W.QDoubleSpinBox()
        box.setAccessibleName(label)
        box.setDecimals(decimals)
        box.setRange(low,high)
        box.setValue(value)
        box.setButtonSymbols(W.QAbstractSpinBox.NoButtons)
        return box

    def populate(self, parts):
        self.parts = parts
        for i,p in enumerate(parts):
            label = f"{i+1} · {p.name}"
            self.moving.addItem(label)
            self.moving.setItemData(i,p.source,Qt.ToolTipRole)
            item = W.QListWidgetItem(label)
            item.setToolTip(p.source)
            item.setCheckState(Qt.Checked)
            self.fixed.addItem(item)
        self.exclude_moving()
        self.compute.setEnabled(len(parts)>=2)
        self.status.setText(_T('已加载 {0} 个零件。').format(len(parts))+(_T('至少需要两个零件。') if len(parts)<2 else _T('勾选本步装入前已经就位的零件。')))

    def exclude_moving(self):
        for i in range(self.fixed.count()):
            item = self.fixed.item(i)
            if i==self.moving.currentIndex():
                item.setCheckState(Qt.Unchecked)
                item.setFlags(item.flags() & ~Qt.ItemIsEnabled)
            else:
                item.setFlags(item.flags() | Qt.ItemIsEnabled)

    def select(self,state):
        for i in range(self.fixed.count()):
            if i!=self.moving.currentIndex():
                self.fixed.item(i).setCheckState(state)

    def browse(self):
        directory = W.QFileDialog.getExistingDirectory(self,_T('选择结果目录'),self.folder.text())
        if directory: self.folder.setText(directory)

    def start(self,operation,callback):
        self.controls.setEnabled(False)
        self.compute.setEnabled(False)
        self.close_btn.setEnabled(False)
        self.job = Job(operation,self)
        self.job.progress.connect(self.status.setText)
        def done():
            job,self.job = self.job,None
            self.controls.setEnabled(True)
            self.close_btn.setEnabled(True)
            self.compute.setEnabled(len(self.parts)>=2)
            if job.error: self.status.setText(job.error)
            else: callback(job.result)
            job.deleteLater()
        self.job.finished.connect(done)
        self.job.start()

    def calculate(self):
        index = self.moving.currentIndex()
        chosen = [p for i,p in enumerate(self.parts) if i!=index and self.fixed.item(i).checkState()==Qt.Checked]
        direction = [box.value() for box in self.axis]
        if not chosen or not any(direction) or not self.folder.text().strip():
            self.status.setText(_T('请勾选已装件，并填写非零方向和结果目录。'))
            return
        directory = Path(self.folder.text().strip())
        moving = self.parts[index]
        params = (direction,self.travel.value(),self.step.value(),self.tol.value())
        self.view.setEnabled(False)
        self.report = None
        def generate(progress):
            directory.mkdir(parents=True,exist_ok=True)
            run_dir = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("%Y%m%d-%H%M%S-"),dir=directory))
            return replay.run(moving,chosen,*params,run_dir/_T('装配回放.html'),progress)
        def ready(report):
            self.report = report
            self.view.setEnabled(True)
            self.status.setText(_T('回放已生成：{report}').format(report=report))
        self.start(generate,ready)

    def open_report(self):
        if not QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(self.report.resolve()))):
            self.status.setText(_T('请用浏览器打开 {self_report}').format(self_report=self.report))

    def reject(self):
        if not self.job: super().reject()

    def closeEvent(self,event):
        if self.job: event.ignore()
        else: super().closeEvent(event)
