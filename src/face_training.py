import argparse

if __package__:
    from . import vision_runtime as runtime
else:
    import vision_runtime as runtime


def getImagesAndLabels(path, folder_name, start_id, detector=None):
    import os
    import numpy as np
    from PIL import Image
    from tqdm import tqdm

    if detector is None:
        detector = runtime.classifier(runtime.load_cv2(), runtime.FACE_CASCADE)
    folder_path = os.path.join(path, folder_name)
    imagePaths = []
    for dirpath, _, filenames in os.walk(folder_path):
        for filename in filenames:
            if filename.endswith('.jpg'):
                imagePaths.append(os.path.join(dirpath, filename))

    faceSamples = []
    ids = []
    for imagePath in tqdm(imagePaths, desc=f"Processing images in folder '{folder_name}'"):
        with Image.open(imagePath) as source:
            img_numpy = np.array(source.convert('L'), 'uint8')
        faces = detector.detectMultiScale(img_numpy)
        for (x, y, w, h) in faces:
            faceSamples.append(img_numpy[y:y + h, x:x + w])
            ids.append(start_id)
    return faceSamples, ids


def main(argv=None):
    parser = argparse.ArgumentParser(description="运行现有的本地模型训练脚本")
    parser.add_argument("--update", action="store_true", help="允许更新现有模型并自动保留旧版备份")
    args = parser.parse_args(argv)
    trainer_file = runtime.TRAINER
    previous = runtime.check_target(trainer_file, args.update)
    path = runtime.SAMPLES
    if not path.is_dir():
        raise FileNotFoundError(f"找不到样本目录：{path}")

    import numpy as np

    cv2 = runtime.load_cv2()
    detector = runtime.classifier(cv2, runtime.FACE_CASCADE)
    recognizer = runtime.existing_recognizer(cv2)
    current_max_id = -1
    if previous is not None:
        recognizer.read(str(trainer_file))
        model_info = recognizer.getLabels()
        if len(model_info) > 0:
            current_max_id = max(model_info)

    folders_to_train = []
    for folder in path.iterdir():
        if folder.is_dir() and not folder.is_symlink():
            trainer_file_folder = trainer_file.parent / f'{folder.name}_trainer.yml'
            if not trainer_file_folder.is_file():
                folders_to_train.append(folder.name)

    all_faces = []
    all_ids = []
    for folder_name in folders_to_train:
        current_max_id += 1
        faces, ids = getImagesAndLabels(path, folder_name, current_max_id, detector)
        all_faces.extend(faces)
        all_ids.extend(ids)

    if not all_faces:
        print("没有可写入的数据，模型未更改。")
        return 0
    if previous is not None:
        recognizer.update(all_faces, np.array(all_ids))
    else:
        recognizer.train(all_faces, np.array(all_ids))

    backup = runtime.save_model(trainer_file, recognizer.write, previous)
    if backup is not None:
        print(f"已保留原模型：{backup}")
    print(f"模型已写入：{trainer_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(runtime.run_cli(main))
