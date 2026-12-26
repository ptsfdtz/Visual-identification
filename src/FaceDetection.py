import argparse

if __package__:
    from . import vision_runtime as runtime
else:
    import vision_runtime as runtime


def main(argv=None):
    parser = argparse.ArgumentParser(description="运行现有的本地检测脚本，按 Esc 退出")
    parser.parse_args(argv)
    cv2 = runtime.load_cv2()
    faceCascade = runtime.classifier(cv2, runtime.FACE_CASCADE)
    eyeCascade = runtime.classifier(cv2, runtime.EYE_CASCADE)
    with runtime.camera(cv2) as cap:
        while True:
            img = runtime.read_frame(cap)
            # 转换成灰度图像
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            # 人脸检测
            faces = faceCascade.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(32, 32)
            )

            # 在检测人脸的基础上检测眼睛，并且只在检测到眼睛的情况下绘制人脸框
            for (x, y, w, h) in faces:
                fac_gray = gray[y: (y+h), x: (x+w)]

                eyes = eyeCascade.detectMultiScale(fac_gray, 1.3, 2)
                if len(eyes) > 0:
                    # 如果检测到眼睛，则绘制人脸矩形框
                    cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0), 2)

            # 显示图像
            cv2.imshow('video', img)

            # 按下ESC退出循环
            if cv2.waitKey(1) == 27:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(runtime.run_cli(main))
