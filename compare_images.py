"""
画像を比較して一致率を計算するやつ 

Python3.13
Gemini 1.5 Flash ～ Gemini Code Assist

2024.11.07 ～ 2025.09.15

"""

import cv2
import numpy as np
import os
import datetime
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk

def compare_images(image1_path, image2_path, method='ORB', nfeatures=500, scaleFactor=1.2, nlevels=8, crossCheck=True, threshold=0.05, diff_threshold=20):
    """
    2枚の画像を比較し、完全一致かどうかを判別する。
    (一致率と相違部分を緑枠で表示した画像を返す。)

    Args:
        image1_path: 画像1のパス
        image2_path: 画像2のパス
        method: 比較手法 ('ORB', 'SIFT', 'AKAZE')
        nfeatures: ORB: 抽出する特徴点の最大数
        scaleFactor: ORB: 特徴点スケール因子
        nlevels: ORB: ピラミッドレベル数
        crossCheck: BFMatcher: 相互一致を有効にするか
        threshold: 特徴点マッチングの一致判定しきい値 (0.0 - 1.0)
        diff_threshold: 差分検出（緑枠）のしきい値 (0 - 255)

    Returns:
        一致率（パーセンテージ）、判定ラベル、相違部分を緑枠で表示した画像
    """
    if not image1_path or not image2_path:
        return 0, "画像未選択", None
    # 画像読み込み
    image1 = cv2.imread(image1_path)
    image2 = cv2.imread(image2_path)

    # 画像が正常に読み込まれたかチェック
    if image1 is None or image2 is None:
        messagebox.showerror("エラー", "画像ファイルの読み込みに失敗しました。\nファイルパスを確認してください。")
        return 0, "読込エラー", None

    # 画像サイズを平均化して調整する
    avg_width = int((image1.shape[1] + image2.shape[1]) / 2)
    avg_height = int((image1.shape[0] + image2.shape[0]) / 2)
    image1 = cv2.resize(image1, (avg_width, avg_height), interpolation=cv2.INTER_AREA)
    image2 = cv2.resize(image2, (avg_width, avg_height), interpolation=cv2.INTER_AREA)

    # 比較用に元画像をコピーしておく
    image1_for_drawing = image1.copy()
    image2_for_drawing = image2.copy()

    # 画像の差分を求める
    diff = cv2.absdiff(image1, image2)
    match_count = np.sum(diff == 0)
    
    # 完全一致判定
    if match_count == image1.shape[0] * image1.shape[1] * image1.shape[2]:
        match_label_text = "完全一致"
    else:
        match_label_text = "不一致"    
        
    # image1 と image2 をグレースケール変換
    gray1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY)

    # --- 選択された手法に応じて特徴量抽出器とマッチャーを設定 ---
    if method == 'SIFT':
        detector = cv2.SIFT_create()
        norm = cv2.NORM_L2
    elif method == 'AKAZE':
        detector = cv2.AKAZE_create()
        norm = cv2.NORM_HAMMING
    else: # ORB (デフォルト)
        try:
            detector = cv2.ORB_create(nfeatures=nfeatures, scaleFactor=scaleFactor, nlevels=nlevels)
        except cv2.error as e:
            messagebox.showerror("パラメータエラー", f"ORB パラメータが不正です。\n{e}")
            return 0, "パラメータエラー", None
        norm = cv2.NORM_HAMMING

    # 特徴点と記述子を計算
    kp1, des1 = detector.detectAndCompute(gray1, None)
    kp2, des2 = detector.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(kp1) == 0 or len(kp2) == 0:
        return 0, "特徴点なし", None

    # 特徴点マッチング (Brute-Force)
    # SIFT/AKAZE(float)では des1.dtype が float32, ORB(binary)では uint8 になる
    if des1.dtype == np.float32 and norm == cv2.NORM_HAMMING:
        norm = cv2.NORM_L2 # float記述子にハミング距離は使えないためL2にフォールバック
    bf = cv2.BFMatcher(norm, crossCheck=crossCheck)
    matches = bf.match(des1, des2)

    # 一致率の計算
    match_percentage = len(matches) / max(len(kp1), len(kp2)) * 100 # 分母を大きい方にする

    # 一致率に基づいた判定
    if match_percentage >= threshold * 100:
        match_label_text = "一致"
    else:
        match_label_text = "不一致"

    # 相違部分を緑枠で表示
    # 閾値処理
    thresh = cv2.threshold(diff, diff_threshold, 255, cv2.THRESH_BINARY)[1]
    
    # 輪郭検出
    thresh = cv2.cvtColor(thresh, cv2.COLOR_BGR2GRAY)  # グレースケールに変換
    contours, hierarchy = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 緑枠の描画
    for i, cnt in enumerate(contours):
        # hierarchy[0][i][3] で外部輪郭かどうかを確認
        if hierarchy[0][i][3] == 1:  #  -1 は、親輪郭が存在しない外部輪郭を示す。
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(image1_for_drawing, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
    # 結合画像の作成    
    # 距離でソートし、上位N個のマッチを描画する (ここでは上位50個)
    matches = sorted(matches, key=lambda x: x.distance)
    good_matches = matches[:50]

    draw_params = dict(matchColor=(0, 255, 0),  # 緑色
                        singlePointColor=(0, 0, 255),  # 赤色
                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    combined_image = cv2.drawMatches(image1_for_drawing, kp1, image2_for_drawing, kp2, good_matches, None, **draw_params)

    return match_percentage, match_label_text, combined_image

class ImageComparatorApp:
    def __init__(self, master):
        self.master = master
        # --- デフォルト値の定義 ---
        self.DEFAULTS = {
            'method': 'ORB', # ORB, SIFT, AKAZE
            'nfeatures': 500, # ORB
            'scaleFactor': 1.2, # ORB
            'nlevels': 8, # ORB
            'crossCheck': True, # BFMatcher
            'threshold': 0.05, # 特徴点マッチングの一致判定しきい値
            'diff_threshold': 20 # 差分検出のしきい値
        }
        master.title("画像比較ツール")
        master.geometry("1200x800")
        master.bind('<Escape>', self.close_window)

        # --- 変数 ---
        self.image1_path = tk.StringVar()
        self.image2_path = tk.StringVar()
        self.method = tk.StringVar(value=self.DEFAULTS['method'])
        self.nfeatures = tk.IntVar(value=self.DEFAULTS['nfeatures'])
        self.scaleFactor = tk.DoubleVar(value=self.DEFAULTS['scaleFactor'])
        self.nlevels = tk.IntVar(value=self.DEFAULTS['nlevels'])
        self.crossCheck = tk.BooleanVar(value=self.DEFAULTS['crossCheck'])
        self.threshold = tk.DoubleVar(value=self.DEFAULTS['threshold'])
        self.diff_threshold = tk.IntVar(value=self.DEFAULTS['diff_threshold'])
        self.photo = None
        self.result_image = None # 保存用の画像データを保持

        # --- GUIレイアウト ---
        # メインフレーム
        main_frame = ttk.Frame(master, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # 左側：コントロールパネル
        controls_frame = ttk.Frame(main_frame, width=350, padding=(0, 0, 10, 0))
        controls_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))

        # 右側：画像表示
        self.canvas = tk.Canvas(main_frame, bg="gray")
        self.canvas.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # --- コントロールパネルのウィジェット ---
        # ファイル選択
        file_frame = ttk.LabelFrame(controls_frame, text="画像ファイル", padding="10")
        file_frame.pack(fill=tk.X, pady=5, anchor='n')
        ttk.Button(file_frame, text="画像1を選択...", command=self.select_image1).pack(fill=tk.X)
        ttk.Label(file_frame, textvariable=self.image1_path, wraplength=280).pack(fill=tk.X)
        ttk.Button(file_frame, text="画像2を選択...", command=self.select_image2).pack(fill=tk.X, pady=(10, 0))
        ttk.Label(file_frame, textvariable=self.image2_path, wraplength=280).pack(fill=tk.X)

        # 比較手法
        method_frame = ttk.LabelFrame(controls_frame, text="比較手法", padding="10")
        method_frame.pack(fill=tk.X, pady=5)
        method_combo = ttk.Combobox(method_frame, textvariable=self.method, values=['ORB', 'SIFT', 'AKAZE'], state="readonly")
        method_combo.pack(fill=tk.X)
        method_combo.bind("<<ComboboxSelected>>", self.on_method_change)

        # ORB パラメータ
        self.orb_frame = ttk.LabelFrame(controls_frame, text="ORB パラメータ", padding="10")
        self.orb_frame.pack(fill=tk.X, pady=5)
        self.create_parameter_control(self.orb_frame, "nfeatures", self.nfeatures, 100, 5000)
        self.create_parameter_control(self.orb_frame, "scaleFactor", self.scaleFactor, 1.01, 2.0)
        self.create_parameter_control(self.orb_frame, "nlevels", self.nlevels, 1, 16)

        self.on_method_change() # 初期状態でORBパラメータの表示を更新

        # Matcher パラメータ
        matcher_frame = ttk.LabelFrame(controls_frame, text="Matcher パラメータ", padding="10")
        matcher_frame.pack(fill=tk.X, pady=5)
        ttk.Checkbutton(matcher_frame, text="crossCheck", variable=self.crossCheck).pack(anchor=tk.W, pady=2)
        self.create_parameter_control(matcher_frame, "threshold", self.threshold, 0.01, 1.0)

        # 差分検出パラメータ
        diff_frame = ttk.LabelFrame(controls_frame, text="差分検出パラメータ (緑枠)", padding="10")
        diff_frame.pack(fill=tk.X, pady=5)
        self.create_parameter_control(diff_frame, "diff_threshold", self.diff_threshold, 0, 255)

        # 実行ボタン
        ttk.Button(controls_frame, text="比較実行", command=self.run_comparison, style="Accent.TButton").pack(fill=tk.X, pady=10)

        # リセットボタン
        ttk.Button(controls_frame, text="デフォルトにリセット", command=self.reset_parameters).pack(fill=tk.X)

        # 結果表示
        result_frame = ttk.LabelFrame(controls_frame, text="結果", padding="10")
        result_frame.pack(fill=tk.X, pady=5)
        self.result_label = ttk.Label(result_frame, text="一致率: -", font=("", 12))
        self.result_label.pack()

        # スタイル設定
        style = ttk.Style()
        style.configure("Accent.TButton", font=("", 10, "bold"))

        # --- メニューバーの作成 ---
        menubar = tk.Menu(master)
        master.config(menu=menubar)

        # ファイルメニュー
        self.file_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="ファイル", menu=self.file_menu)
        self.file_menu.add_command(label="結果を画像に保存", command=self.save_result_image, state="disabled")

        help_menu = tk.Menu(menubar, tearoff=0)
        menubar.add_cascade(label="ヘルプ", menu=help_menu)
        help_menu.add_command(label="用語解説", command=self.show_help)

    def create_parameter_control(self, parent, text, variable, from_, to):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=2)
        ttk.Label(frame, text=f"{text}:", width=12).pack(side=tk.LEFT)

        # 値を入力するエントリー
        entry = ttk.Entry(frame, textvariable=variable, width=8)
        entry.pack(side=tk.RIGHT, padx=(5, 0))

        # 値を調整するスライダー
        slider = ttk.Scale(frame, from_=from_, to=to, variable=variable, orient=tk.HORIZONTAL)
        slider.pack(fill=tk.X, expand=True, padx=5)

        # エントリーでEnterキーが押されたときにフォーカスを外す（値の確定）
        entry.bind("<Return>", lambda event: self.master.focus_set())


    def select_image1(self):
        path = filedialog.askopenfilename(title="比較元の画像を選択")
        if path:
            self.image1_path.set(path)

    def select_image2(self):
        path = filedialog.askopenfilename(title="比較対象の画像を選択")
        if path:
            self.image2_path.set(path)

    def on_method_change(self, event=None):
        # ORBが選択されている場合のみORBパラメータを有効化
        if self.method.get() == 'ORB':
            for child in self.orb_frame.winfo_children():
                child.state(['!disabled'])
        else:
            for child in self.orb_frame.winfo_children():
                child.state(['disabled'])

    def close_window(self, event=None):
        """ウィンドウを閉じる"""
        self.master.destroy()

    def reset_parameters(self):
        """パラメータをデフォルト値にリセットする"""
        self.method.set(self.DEFAULTS['method'])
        self.nfeatures.set(self.DEFAULTS['nfeatures'])
        self.scaleFactor.set(self.DEFAULTS['scaleFactor'])
        self.nlevels.set(self.DEFAULTS['nlevels'])
        self.crossCheck.set(self.DEFAULTS['crossCheck'])
        self.threshold.set(self.DEFAULTS['threshold'])
        self.diff_threshold.set(self.DEFAULTS['diff_threshold'])
        self.on_method_change() # ORBパラメータの表示状態を更新

    def save_result_image(self):
        """比較結果の画像をファイルに保存する"""
        if self.result_image is None:
            messagebox.showwarning("保存不可", "保存できる画像がありません。")
            return

        # --- Pillowを使って日本語を描画するためのヘルパー関数 ---
        def put_text_pil(img, text, pos, font_path, font_size, color):
            pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil_img)
            try:
                font = ImageFont.truetype(font_path, font_size)
            except IOError:
                # フォントが見つからない場合はOpenCVのデフォルトフォントで描画
                # この場合、日本語は文字化けします
                cv2.putText(img, "Font not found. Japanese may not be displayed.", (10, pos[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
                return img
            draw.text(pos, text, font=font, fill=color)
            return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

        try:
            from PIL import ImageDraw, ImageFont
            # --- 保存する画像にパラメータ情報を追記する処理 ---
            # 1. パラメータと結果のテキストを作成
            params_text = []
            params_text.append(f"比較手法: {self.method.get()}")
            if self.method.get() == 'ORB':
                params_text.append(f"  - nfeatures: {self.nfeatures.get()}")
                params_text.append(f"  - scaleFactor: {self.scaleFactor.get():.2f}")
                params_text.append(f"  - nlevels: {self.nlevels.get()}")
            params_text.append(f"crossCheck: {self.crossCheck.get()}")
            params_text.append(f"threshold: {self.threshold.get()}")
            params_text.append(f"diff_threshold: {self.diff_threshold.get()}")
            params_text.append("-" * 40)
            params_text.append(f"結果: {self.result_label.cget('text')}")

            # 2. テキストを描画するフッター領域を作成
            font_path = "C:/Windows/Fonts/meiryo.ttc" # Windowsのメイリオフォント
            font_size = 15
            line_height = font_size + 10
            footer_height = line_height * len(params_text) + 20 # 上下のパディング
            
            original_h, original_w, _ = self.result_image.shape
            footer = np.zeros((footer_height, original_w, 3), dtype=np.uint8)

            # 3. フッターにテキストを描画
            y_pos = 10
            for line in params_text:
                footer = put_text_pil(footer, line, (10, y_pos), font_path, font_size, (255, 255, 255))
                y_pos += line_height

            # 4. 元の画像とフッターを結合
            image_to_save = cv2.vconcat([self.result_image, footer])
        except ImportError:
            messagebox.showwarning("Pillow未インストール", "結果画像へのパラメータ追記にはPillowが必要です。\npip install Pillow")
            image_to_save = self.result_image # Pillowがない場合は元の画像のみ保存

        # --- ファイル保存処理 ---
        try:
            script_dir = os.path.dirname(__file__)
            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"result_{timestamp}.png"
            save_path = os.path.join(script_dir, filename)

            cv2.imwrite(save_path, image_to_save)
            messagebox.showinfo("保存完了", f"画像を保存しました:\n{save_path}")
        except Exception as e:
            messagebox.showerror("保存エラー", f"画像の保存中にエラーが発生しました:\n{e}")

    def show_help(self):
        """用語解説のヘルプウィンドウを表示する"""
        help_window = tk.Toplevel(self.master)
        help_window.title("用語解説")
        help_window.geometry("700x600")

        # テキストエリアとスクロールバーを作成
        text_frame = ttk.Frame(help_window)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        text_widget = tk.Text(text_frame, wrap=tk.WORD, padx=10, pady=10, font=("", 10))
        scrollbar = ttk.Scrollbar(text_frame, command=text_widget.yview)
        text_widget.config(yscrollcommand=scrollbar.set)

        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        text_widget.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # タグ（スタイル）の設定
        text_widget.tag_configure("h1", font=("", 12, "bold"), spacing3=10)
        text_widget.tag_configure("code", font=("Courier", 9), background="#f0f0f0", lmargin1=20, lmargin2=20, relief=tk.SOLID, borderwidth=1)

        # --- ↓↓↓ readme.md からヘルプコンテンツを読み込む ↓↓↓ ---
        try:
            # readme.mdのパスをスクリプトからの相対パスで指定
            import os
            script_dir = os.path.dirname(__file__)
            readme_path = os.path.join(script_dir, "readme.md")
            with open(readme_path, 'r', encoding='utf-8') as f:
                in_code_block = False
                for line in f:
                    if line.strip().startswith('1. ') or line.strip().startswith('2. '):
                        text_widget.insert(tk.END, line, "h1")
                    else:
                        text_widget.insert(tk.END, line)
        except FileNotFoundError:
            messagebox.showwarning("ファイル未検出", "readme.md ファイルが見つかりませんでした。")
        
        text_widget.config(state=tk.DISABLED) # 読み取り専用にする
        # --- ↑↑↑ readme.md からヘルプコンテンツを読み込む ↑↑↑ ---

    def run_comparison(self):
        match_percentage, match_label_text, combined_image = compare_images(
            self.image1_path.get(),
            self.image2_path.get(),
            method=self.method.get(),
            nfeatures=self.nfeatures.get(),
            scaleFactor=self.scaleFactor.get(),
            nlevels=self.nlevels.get(),
            crossCheck=self.crossCheck.get(),
            threshold=self.threshold.get(),
            diff_threshold=self.diff_threshold.get()
        )

        self.result_label.config(text=f"一致率: {match_percentage:.2f}% ({match_label_text})")

        # 保存用画像データを更新し、メニューの状態を更新
        self.result_image = combined_image
        if self.result_image is not None:
            self.file_menu.entryconfig("結果を画像に保存", state="normal")
        else:
            self.file_menu.entryconfig("結果を画像に保存", state="disabled")

        if combined_image is not None:
            # Tkinterで表示できるように画像を変換
            img_rgb = cv2.cvtColor(combined_image, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)

            # Canvasのサイズに合わせてリサイズ
            canvas_width = self.canvas.winfo_width()
            canvas_height = self.canvas.winfo_height()
            if canvas_width > 1 and canvas_height > 1:
                pil_img.thumbnail((canvas_width, canvas_height), Image.Resampling.LANCZOS)

            self.photo = ImageTk.PhotoImage(image=pil_img)
            self.canvas.delete("all")
            self.canvas.create_image(
                canvas_width / 2, canvas_height / 2,
                anchor=tk.CENTER, image=self.photo
            )

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageComparatorApp(root)
    root.mainloop()