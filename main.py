# --- (import文などは変更なし) ---
import os
import cv2
import numpy as np
from PIL import Image as PILImage, ImageSequence, ImageDraw, ImageFont

from kivy.app import App
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image as KivyImage
from kivy.clock import Clock
from kivy.graphics.texture import Texture
from kivy.lang import Builder
from kivy.uix.popup import Popup
from kivy.uix.label import Label

import platform
from kivy.core.text import LabelBase, DEFAULT_FONT
from kivy.resources import resource_add_path
# import os # 2回目なので不要

# (フォント登録処理は変更なし)
if platform.system() == "Windows":
    font_path_regular = "C:/Windows/Fonts/meiryo.ttc"
    font_path_bold = "C:/Windows/Fonts/meiryob.ttc"
    if os.path.exists(font_path_regular) and os.path.exists(font_path_bold):
        resource_add_path(os.path.dirname(font_path_regular))
        LabelBase.register(DEFAULT_FONT,
                           fn_regular=os.path.basename(font_path_regular),
                           fn_bold=os.path.basename(font_path_bold))
        print(f"日本語フォントとして'{os.path.basename(font_path_regular)}'を登録しました。")
    else:
        print("警告: 指定された日本語フォントファイルが見つかりません。")

class FaceDetector:
    def __init__(self, prototxt_path, model_path, confidence_threshold=0.5):
        ### デバッグ ### モデルファイルが存在するか確認
        print(f"Prototxt path: {prototxt_path}")
        print(f"Model path: {model_path}")
        if not os.path.exists(prototxt_path) or not os.path.exists(model_path):
            print("!!!!!! エラー: モデルファイルが見つかりません。パスを確認してください。 !!!!!!")
            raise FileNotFoundError("DNNモデルファイルが見つかりません。")
        
        try:
            self.net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)
            self.confidence_threshold = confidence_threshold
            print("OpenCV DNN Face Detector initialized successfully.")
        except cv2.error as e:
            print(f"!!!!!! cv2.error: OpenCVがモデルを読み込めませんでした。ファイルが破損している可能性があります。 !!!!!!")
            raise e

    def detect_faces(self, frame):
        # (このメソッドの中身は変更なし)
        (h, w) = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                     (300, 300), (104.0, 177.0, 123.0))
        self.net.setInput(blob)
        detections = self.net.forward()
        face_locations = []
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                face_locations.append((startY, endX, endY, startX))
        return face_locations

class FaceRecognitionSystem:
    # (__init__からprocess_frameまで、すべて変更なし)
    def __init__(self):
        # --- ▼▼▼ このデバッグコードを追加 ▼▼▼ ---
        script_dir = os.path.dirname(os.path.abspath(__file__))
        print("--- デバッグ情報 ---")
        print(f"スクリプトがあるディレクトリ: {script_dir}")
        try:
            print(f"ディレクトリ内のファイル一覧: {os.listdir(script_dir)}")
        except Exception as e:
            print(f"ファイル一覧の取得に失敗: {e}")
        print("--------------------")
        # --- ▲▲▲ 追加ここまで ▲▲▲ ---
        script_dir = os.path.dirname(os.path.abspath(__file__))
        prototxt_path = os.path.join(script_dir, "deploy.prototxt.txt")
        model_path = os.path.join(script_dir, "res10_300x300_ssd_iter_140000.caffemodel")
        self.face_detector = FaceDetector(prototxt_path, model_path)
        self.mosaic_enabled = False
        self.laughing_man_enabled = False
        self.cartoon_enabled = False
        self.ascii_enabled = False
        self.laughing_man_frames = []
        try:
            script_path = os.path.abspath(__file__)
            script_dir = os.path.dirname(script_path)
            gif_path = os.path.join(script_dir, 'img_mark_04.gif')
            gif = PILImage.open(gif_path)
            for frame in ImageSequence.Iterator(gif):
                self.laughing_man_frames.append(frame.convert('RGBA'))
        except FileNotFoundError:
            self.laughing_man_frames = None
        self.current_frame_index = 0
        self.ASCII_CHARS = "@%#*+=-:. "
        try:
            self.ascii_font = ImageFont.truetype("cour.ttf", 10)
        except IOError:
            self.ascii_font = ImageFont.load_default()
    def overlay_image(self, background, overlay, x, y):
        bg_h, bg_w, _ = background.shape
        ol_h, ol_w, _ = overlay.shape
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + ol_w, bg_w), min(y + ol_h, bg_h)
        ol_x1, ol_y1 = max(0, -x), max(0, -y)
        ol_x2, ol_y2 = ol_x1 + (x2 - x1), ol_y1 + (y2 - y1)
        if ol_x1 >= ol_x2 or ol_y1 >= ol_y2: return
        roi = background[y1:y2, x1:x2]
        ol_crop = overlay[ol_y1:ol_y2, ol_x1:ol_x2]
        if ol_crop.shape[2] == 4:
            overlay_bgr = ol_crop[:, :, :3]
            alpha_mask = ol_crop[:, :, 3] / 255.0
            alpha = cv2.merge([alpha_mask, alpha_mask, alpha_mask])
            blended_roi = cv2.convertScaleAbs(roi * (1 - alpha) + overlay_bgr * alpha)
            background[y1:y2, x1:x2] = blended_roi
        else:
            background[y1:y2, x1:x2] = ol_crop
    def apply_cartoon_effect(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
        color = cv2.bilateralFilter(frame, 9, 250, 250)
        cartoon = cv2.bitwise_and(color, color, mask=edges)
        return cartoon
    def apply_pixel_mosaic(self, image, block_size=25):
        (h, w) = image.shape[:2]
        if h <= 0 or w <= 0: return image
        small_image = cv2.resize(image, (max(1, w // block_size), max(1, h // block_size)), interpolation=cv2.INTER_LINEAR)
        mosaic_image = cv2.resize(small_image, (w, h), interpolation=cv2.INTER_NEAREST)
        return mosaic_image
    def apply_ascii_art_effect(self, frame):
        height, width, _ = frame.shape
        aspect_ratio = height / width
        new_width = 120
        new_height = int(new_width * aspect_ratio * 0.55)
        resized_gray_frame = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (new_width, new_height))
        pixels = resized_gray_frame.flatten()
        ascii_str = "".join([self.ASCII_CHARS[pixel // 28] for pixel in pixels])
        ascii_img = PILImage.new('RGB', (width, height), 'black')
        draw = ImageDraw.Draw(ascii_img)
        ascii_lines = "\n".join([ascii_str[i:i + new_width] for i in range(0, len(ascii_str), new_width)])
        draw.multiline_text((10, 10), ascii_lines, font=self.ascii_font, fill='white')
        return ascii_img
    def process_frame(self, frame):
        if self.ascii_enabled:
            final_pil_image = self.apply_ascii_art_effect(frame)
            return cv2.cvtColor(np.array(final_pil_image), cv2.COLOR_RGB2BGR)
        processed_frame = frame.copy()
        if self.cartoon_enabled:
            processed_frame = self.apply_cartoon_effect(processed_frame)
        face_locations = self.face_detector.detect_faces(processed_frame)
        current_pil_frame = None
        if self.laughing_man_enabled and self.laughing_man_frames:
            current_pil_frame = self.laughing_man_frames[self.current_frame_index]
            self.current_frame_index = (self.current_frame_index + 1) % len(self.laughing_man_frames)
        for (top, right, bottom, left) in face_locations:
            if self.laughing_man_enabled and current_pil_frame:
                face_width, face_height = right - left, bottom - top
      # --- ▼▼▼ ここの 0.6 を 0.3 に変更 ▼▼▼ ---VERTICAL_SHIFT_RATIOは、好みに合わせて自由に調整できます。まだ高いと感じる場合 → 数値をさらに小さくする（例: 0.25）
                HEAD_WIDTH_SCALE, VERTICAL_SHIFT_RATIO = 1.8, 0.3                      
                new_width = int(face_width * HEAD_WIDTH_SCALE)
                new_height = int(new_width * (current_pil_frame.height / current_pil_frame.width))
                resized_mark_pil = current_pil_frame.resize((new_width, new_height), PILImage.BILINEAR)
                overlay_img = cv2.cvtColor(np.array(resized_mark_pil), cv2.COLOR_RGBA2BGRA)
                pos_x, pos_y = left - int((new_width - face_width) / 2), top - int(face_height * VERTICAL_SHIFT_RATIO)
                self.overlay_image(processed_frame, overlay_img, pos_x, pos_y)
            elif self.mosaic_enabled:
                face_region = processed_frame[top:bottom, left:right]
                mosaic_face = self.apply_pixel_mosaic(face_region, block_size=25)
                processed_frame[top:bottom, left:right] = mosaic_face
                cv2.rectangle(processed_frame, (left, top), (right, bottom), (0, 255, 0), 2)
            elif not self.cartoon_enabled:
                cv2.rectangle(processed_frame, (left, top), (right, bottom), (0, 255, 0), 2)
        return processed_frame

class MorphCamApp(App):
    def build(self):
        return Builder.load_file('morphcam.kv')

    def on_start(self):
        try:
            self.system = FaceRecognitionSystem()
        except Exception as e:
            ### デバッグ ### FaceRecognitionSystemの初期化でエラーが起きたら表示
            print(f"!!!!!! FaceRecognitionSystemの初期化中にエラーが発生しました: {e} !!!!!!")
            self.show_popup("致命的なエラー", f"システムの初期化に失敗しました:\n{e}")
            return

        if self.system.laughing_man_frames is None:
            self.show_popup("警告", "img_mark_04.gifが見つかりません。")

        self.capture = cv2.VideoCapture(1)
        if not self.capture.isOpened():
            ### デバッグ ### カメラが開けなかったことを明確に表示
            print("!!!!!! エラー: カメラ 1 を開けませんでした。 !!!!!!")
            self.show_popup("エラー", "カメラを開けませんでした。")
            return
        
        ### デバッグ ### カメラが開けたことを確認
        print("カメラが正常に開かれました。アップデートを開始します。")
        Clock.schedule_interval(self.update, 1.0 / 30.0)

    def update(self, dt):
        ret, frame = self.capture.read()
        if not ret:
            ### デバッグ ### フレームが読み込めなかった場合にメッセージを表示
            # print("フレームの読み込みに失敗しました。") # 毎フレーム表示されるとうるさいので、最初はコメントアウト
            return

        try:
            processed_frame = self.system.process_frame(frame)
            buffer = cv2.flip(processed_frame, 0).tobytes()
            texture = Texture.create(
                size=(processed_frame.shape[1], processed_frame.shape[0]), colorfmt='bgr'
            )
            texture.blit_buffer(buffer, colorfmt='bgr', bufferfmt='ubyte')
            self.root.ids.camera_feed.texture = texture
        except Exception as e:
            ### デバッグ ### フレーム処理や描画でエラーが起きたら表示
            print(f"!!!!!! updateループ中にエラーが発生: {e} !!!!!!")
            # エラーが起きても止まらないように、スケジューリングをキャンセル
            Clock.unschedule(self.update)

    # (toggle_effectから下は変更なし)
    def toggle_effect(self, effect_name):
        effect_flag = f"{effect_name}_enabled"
        if effect_name == 'laughing_man' and self.system.laughing_man_frames is None:
            self.show_popup("エラー", "'笑い男'機能は使用できません。")
            return
        is_turning_on = not getattr(self.system, effect_flag, False)
        self.system.mosaic_enabled = False
        self.system.laughing_man_enabled = False
        self.system.cartoon_enabled = False
        self.system.ascii_enabled = False
        if is_turning_on:
            setattr(self.system, effect_flag, True)
    def show_popup(self, title, text):
        popup = Popup(title=title,
                      content=Label(text=text),
                      size_hint=(None, None), size=(400, 200))
        popup.open()
    def on_stop(self):
        if hasattr(self, 'capture') and self.capture:
            self.capture.release()

if __name__ == '__main__':
    MorphCamApp().run()