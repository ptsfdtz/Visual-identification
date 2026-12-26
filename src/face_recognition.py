import argparse

if __package__:
    from . import vision_runtime as runtime
else:
    import vision_runtime as runtime

name_id_mapping = {0: 'THR', 1: 'SXP', 2: 'HJY',3: 'MBN'}  #用户输入姓名和ID的关系


def main(argv=None):
    parser = argparse.ArgumentParser(description="使用现有本地模型运行原演示，按 Esc 退出")
    parser.parse_args(argv)
    runtime.require_file(runtime.TRAINER)
    cv2 = runtime.load_cv2()
    recognizer = runtime.existing_recognizer(cv2)
    recognizer.read(str(runtime.TRAINER))
    faceCascade = runtime.classifier(cv2, runtime.FACE_CASCADE)
    font = cv2.FONT_HERSHEY_SIMPLEX

    with runtime.camera(cv2) as cam:
        minW = 0.1 * cam.get(3)
        minH = 0.1 * cam.get(4)
        while True:
            img = runtime.read_frame(cam)
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            faces = faceCascade.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(int(minW), int(minH))
            )

            all_low_confidence = True

            for (x, y, w, h) in faces:
                cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                idnum, confidence = recognizer.predict(gray[y:y + h, x: x + w])

                if confidence < 70:
                    name = name_id_mapping.get(idnum, 'Unknown')
                    confidence_text = "{0}%".format(round(100 - confidence))

                    cv2.putText(img, str(name), (x + 5, y - 5), font, 1, (0, 0, 255), 1)
                    cv2.putText(img, str(confidence_text), (x + 5, y + h - 5), font, 1, (0, 0, 0), 1)
                    all_low_confidence = False
                    break

            if all_low_confidence:
                for (x, y, w, h) in faces:
                    cv2.putText(img, 'Unknown', (x + 5, y - 5), font, 1, (0, 0, 255), 1)
                    cv2.putText(img, 'Confidence too low', (x + 5, y + h - 5), font, 1, (0, 0, 0), 1)

            cv2.imshow('camera', img)
            k = cv2.waitKey(10)
            if k == 27:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(runtime.run_cli(main))
