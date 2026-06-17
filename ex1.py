import cv2
from ultralytics import YOLO

# モデル読み込み
model = YOLO("yolov8n.pt")

# 画像読み込み
img = cv2.imread("ex1-26.png")

# 読み込み確認
if img is None:
    print("画像 ex1-26.png が見つかりません")
    exit()

# 推論実行
results = model.predict("ex1-26.png", conf=0.1)

person_count = 0

for r in results:
    for box in r.boxes:
        cls = int(box.cls[0])

        # personクラス
        if cls == 0:
            person_count += 1

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # 赤枠描画
            cv2.rectangle(
                img,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                2
            )

print("人物数:", person_count)

# 結果保存
cv2.imwrite("result.png", img)

print("結果画像を result.png に保存しました")

# 画面表示
cv2.imshow("result", img)
cv2.waitKey(0)
cv2.destroyAllWindows()