import argparse

if __package__:
    from . import vision_runtime as runtime
else:
    import vision_runtime as runtime


def collect(cv2, face_id, total_samples, progress, root=None):
    face_detector = runtime.classifier(cv2, runtime.FACE_CASCADE)
    writer = runtime.SampleWriter(root if root is not None else runtime.SAMPLES, face_id)
    count = 0
    with runtime.camera(cv2) as cap, progress(total=total_samples) as pbar:
        print("正在采集。按 Esc 提前结束。")
        while count < total_samples:
            img = runtime.read_frame(cap)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = face_detector.detectMultiScale(gray, 1.3, 5)
            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x+w, y+h), (255, 0, 0))
                writer.save(cv2, gray[y:y + h, x:x + w])
                count += 1
                pbar.update(1)
                cv2.imshow('image', img)
                if count >= total_samples:
                    break
            if cv2.waitKey(1) == 27:
                break
    return count


def main(argv=None):
    parser = argparse.ArgumentParser(description="运行现有的本地采集脚本")
    parser.add_argument("--user-id", type=runtime.user_id, help="非负整数编号，不提供时交互输入")
    parser.add_argument("--samples", type=runtime.positive_count, default=2000, help="本次样本数量，默认 2000")
    args = parser.parse_args(argv)
    face_id = args.user_id
    if face_id is None:
        try:
            face_id = runtime.user_id(input("请输入用户编号（非负整数）："))
        except argparse.ArgumentTypeError as error:
            parser.error(str(error))

    from tqdm import tqdm

    saved = collect(runtime.load_cv2(), face_id, args.samples, tqdm)
    print(f"本次已保存 {saved} 份样本。")
    return 0


if __name__ == "__main__":
    raise SystemExit(runtime.run_cli(main))
