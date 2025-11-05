import tkinter as tk
from tkinter import filedialog, messagebox
import os
import platform
try:
    from tkinterdnd2 import DND_FILES, TkinterDnD
except ImportError:
    import tkinter as TkinterDnD 
    DND_FILES = None

# 后台处理函数
def f1(user_prompt: str, file_location: str, state="CONTINUE") -> list:
    if state == "RESET":
        return ["会话已重置", None]
    
    if not file_location:
        return ["错误：请先上传KiCad原理图", None]
    
    if not file_location.lower().endswith(('.kicad_sch', '.sch')):
        return ["错误：仅支持KiCad原理图文件(.kicad_sch)", None]
    
    # 实际应用中这里会调用大模型处理电路图
    new_path = os.path.join(os.path.dirname(file_location), f"modified_{os.path.basename(file_location)}")
    return ["已更新器件参数，功率优化完成。点击下方按钮可查看修改后的电路图", new_path]

class KicadAssistantApp:
    def __init__(self, root):
        self.root = root
        self.root.title("KiCad电路助手")
        self.root.geometry("800x600")
        self.root.minsize(700, 550)  # 设置最小窗口尺寸防止按钮被遮挡
        
        # 状态变量
        self.current_file = None
        self.output_file = None
        
        # UI布局
        self.create_widgets()
    
    def create_widgets(self):
        # 主容器框架，确保底部按钮区域不被遮挡
        main_frame = tk.Frame(self.root)
        main_frame.pack(fill="both", expand=True, padx=10, pady=10)
        
        # 输入文字区域
        input_frame = tk.LabelFrame(main_frame, text="输入文字", padx=5, pady=5)
        input_frame.pack(fill="x", pady=(0, 10))
        
        self.text_input = tk.Text(input_frame, height=5)
        self.text_input.pack(fill="x", padx=5, pady=5)
        
        # 文件上传区域
        file_frame = tk.LabelFrame(main_frame, text="原理图文件", padx=5, pady=5)
        file_frame.pack(fill="x", pady=(0, 10))
        
        self.file_label = tk.Label(file_frame, text="拖拽文件至此或点击上传", 
                                  relief="groove", height=3, 
                                  bg="#f0f0f0", padx=5, pady=5)
        self.file_label.pack(fill="x", padx=5, pady=5)
        
        # 注册拖拽事件
        if hasattr(self.file_label, 'dnd_bind'):
            self.file_label.dnd_bind('<<Drop>>', self.on_drop)
            self.file_label.dnd_bind('<<DragEnter>>', self.on_drag_enter)
            self.file_label.dnd_bind('<<DragLeave>>', self.on_drag_leave)
        
        self.file_label.bind("<Button-1>", self.upload_file)
        
        # 操作按钮区域 - 水平排列
        btn_frame = tk.Frame(main_frame)
        btn_frame.pack(fill="x", pady=(0, 15))
        
        # 左侧按钮组
        left_btn_frame = tk.Frame(btn_frame)
        left_btn_frame.pack(side="left")
        
        tk.Button(left_btn_frame, text="清除文字", command=self.clear_text, 
                 width=10, height=1).pack(side="left", padx=(0, 5))
        
        tk.Button(left_btn_frame, text="清除文件", command=self.clear_file, 
                 width=10, height=1).pack(side="left")
        
        # 右侧提交按钮
        tk.Button(btn_frame, text="提交", command=self.submit, 
                 bg="#4CAF50", fg="white", width=10, height=1).pack(side="right")
        
        # 大模型回答区域 - 放在滚动区域内
        response_frame = tk.LabelFrame(main_frame, text="大模型回答", padx=5, pady=5)
        response_frame.pack(fill="both", expand=True, pady=(0, 10))
        
        # 滚动条容器
        scroll_frame = tk.Frame(response_frame)
        scroll_frame.pack(fill="both", expand=True)
        
        # 滚动条
        scrollbar = tk.Scrollbar(scroll_frame)
        scrollbar.pack(side="right", fill="y")
        
        # 文本区域
        self.response_area = tk.Text(scroll_frame, height=12, state="disabled",
                                    yscrollcommand=scrollbar.set)
        self.response_area.pack(side="left", fill="both", expand=True)
        
        scrollbar.config(command=self.response_area.yview)
        
        # 底部功能按钮区域 - 使用独立的框架确保不被遮挡
        bottom_frame = tk.Frame(self.root)
        bottom_frame.pack(fill="x", padx=10, pady=10)
        
        # 左侧操作按钮
        tk.Button(bottom_frame, text="打开文件", command=self.open_file, 
                 width=15, height=1).pack(side="left")
        
        tk.Button(bottom_frame, text="打开文件位置", command=self.open_file_location, 
                 width=15, height=1).pack(side="left", padx=10)
        
        # 右侧新对话按钮
        tk.Button(bottom_frame, text="新对话", command=self.new_conversation, 
                 bg="#2196F3", fg="white", width=15, height=1).pack(side="right")
    
    def upload_file(self, event=None):
        file_path = filedialog.askopenfilename(
            filetypes=[("KiCad原理图", "*.kicad_sch"), ("所有文件", "*.*")]
        )
        if file_path:
            self.current_file = file_path
            self.file_label.config(text=os.path.basename(file_path), bg="#e0e0ff")
    
    def on_drag_enter(self, event):
        self.file_label.config(bg="#c1e1c1")
    
    def on_drag_leave(self, event):
        self.file_label.config(bg="#f0f0f0")
    
    def on_drop(self, event):
        self.file_label.config(bg="#f0f0f0")
        if event.data:
            files = event.data.split()
            if files:
                file_path = files[0].strip("{}")
                if file_path.lower().endswith(('.kicad_sch', '.sch')):
                    self.current_file = file_path
                    self.file_label.config(text=os.path.basename(file_path), bg="#e0e0ff")
                else:
                    messagebox.showwarning("文件类型错误", "请上传KiCad原理图文件(.kicad_sch)")
    
    def clear_text(self):
        self.text_input.delete("1.0", tk.END)
    
    def clear_file(self):
        self.current_file = None
        self.file_label.config(text="拖拽文件至此或点击上传", bg="#f0f0f0")
    
    def submit(self):
        prompt = self.text_input.get("1.0", "end-1c").strip()
        
        if not prompt:
            messagebox.showwarning("输入错误", "请输入指令")
            return
        
        if not self.current_file:
            messagebox.showwarning("文件错误", "请先上传原理图文件")
            return
        
        try:
            result = f1(prompt, self.current_file)
        except Exception as e:
            result = [f"处理错误: {str(e)}", None]
        
        self.response_area.config(state="normal")
        self.response_area.delete("1.0", tk.END)
        self.response_area.insert(tk.END, result[0])
        self.response_area.config(state="disabled")
        
        self.output_file = result[1]
        
        if result[1]:
            messagebox.showinfo("处理完成", "电路原理图已更新")
    
    def open_file(self):
        if self.output_file and os.path.exists(self.output_file):
            try:
                if platform.system() == "Windows":
                    os.startfile(self.output_file)
                elif platform.system() == "Darwin":
                    os.system(f"open '{self.output_file}'")
                else:  # Linux
                    os.system(f"xdg-open '{self.output_file}'")
            except Exception as e:
                messagebox.showerror("打开失败", f"无法打开文件: {str(e)}")
        else:
            messagebox.showwarning("文件错误", "没有可打开的文件")
    
    def open_file_location(self):
        if self.output_file:
            folder = os.path.dirname(self.output_file)
            if os.path.exists(folder):
                try:
                    if platform.system() == "Windows":
                        os.startfile(folder)
                    elif platform.system() == "Darwin":
                        os.system(f"open '{folder}'")
                    else:  # Linux
                        os.system(f"xdg-open '{folder}'")
                except Exception as e:
                    messagebox.showerror("打开失败", f"无法打开文件夹: {str(e)}")
            else:
                messagebox.showwarning("位置错误", f"文件夹不存在: {folder}")
        else:
            messagebox.showwarning("位置错误", "文件位置不可用")
    
    def new_conversation(self):
        self.clear_text()
        self.clear_file()
        
        self.response_area.config(state="normal")
        self.response_area.delete("1.0", tk.END)
        self.response_area.config(state="disabled")
        
        try:
            f1("", "", "RESET")
        except:
            pass
        
        self.output_file = None
        # messagebox.showinfo("新对话", "已开始新对话")

if __name__ == "__main__":
    if 'TkinterDnD' in globals() and TkinterDnD != tk:
        root = TkinterDnD.Tk()
    else:
        root = tk.Tk()
    
    app = KicadAssistantApp(root)
    root.mainloop()