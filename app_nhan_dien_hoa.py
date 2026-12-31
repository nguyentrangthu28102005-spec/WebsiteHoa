import json
import os
import re
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import gradio as gr
import tensorflow as tf


APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "efficientnetb0_11_nhan.keras"
LABELS_PATH = APP_DIR / "ten_11_nhan.json"


def clean_model_config(value):
    if isinstance(value, dict):
        class_name = value.get("class_name")
        config = value.get("config", {})

        if class_name in ("VarianceScaling", "GlorotUniform"):
            for key in ("input_axes", "output_axes"):
                if key in config and config[key] is None:
                    del config[key]

        if class_name == "BatchNormalization" and config.get("renorm") is False:
            config.pop("renorm", None)
            config.pop("renorm_clipping", None)
            config.pop("renorm_momentum", None)

        if class_name == "Dense" and config.get("quantization_config") is None:
            config.pop("quantization_config", None)

        for child in value.values():
            clean_model_config(child)

    elif isinstance(value, list):
        for child in value:
            clean_model_config(child)


def load_flower_model():
    with TemporaryDirectory() as temp_dir:
        compatible_path = Path(temp_dir) / "efficientnet_compatible.keras"

        with ZipFile(MODEL_PATH, "r") as original:
            config = json.loads(original.read("config.json"))
            clean_model_config(config)

            with ZipFile(compatible_path, "w") as compatible:
                for entry in original.infolist():
                    if entry.filename == "config.json":
                        contents = json.dumps(config).encode("utf-8")
                    else:
                        contents = original.read(entry)
                    compatible.writestr(entry, contents)

        return tf.keras.models.load_model(str(compatible_path), compile=False)


for path in (MODEL_PATH, LABELS_PATH):
    if not path.is_file():
        raise FileNotFoundError(f"Hãy đặt {path.name} cùng thư mục với app.py.")

labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
model = load_flower_model()

other_ids = [
    index for index, label in enumerate(labels)
    if label.strip().casefold() in {"khac", "khác"}
]

if len(labels) != 11 or len(other_ids) != 1 or model.output_shape[-1] != 11:
    raise ValueError("Số nhãn trong tệp JSON không khớp với đầu ra mô hình.")

OTHER_ID = other_ids[0]
IMAGE_SIZE = tuple(model.input_shape[1:3])
print("Đã tải mô hình EfficientNetB0 11 nhãn.")

UNKNOWN_EMBLEM = "Chưa xác nhận thông tin quốc hoa cho nhãn này."

# Tên tiếng Việt, tên tiếng Anh, đặc điểm, đất, hương, cách trồng, biểu tượng.
FLOWERS = {
    "carnation": (
        "Hoa cẩm chướng", "Carnation",
        "Mép cánh thường có răng cưa hoặc gợn sóng. Nhiều giống có cánh xếp lớp.",
        "Đất tơi, giàu hữu cơ và thoát nước tốt.",
        "Một số giống có mùi gợi đinh hương.",
        "Gieo hạt hoặc giâm cành ở nơi có nắng và thoáng khí.",
        UNKNOWN_EMBLEM,
    ),
    "daffodil": (
        "Hoa thủy tiên vàng", "Daffodil",
        "Phần giữa hoa có dạng chiếc kèn. Hoa thường có màu vàng hoặc trắng.",
        "Đất tơi, thoát nước tốt.",
        "Hương thơm thay đổi tùy giống.",
        "Trồng bằng củ vào mùa thu ở vùng có mùa đông mát hoặc lạnh.",
        "Hoa thủy tiên là biểu tượng của xứ Wales, thuộc Vương quốc Anh.",
    ),
    "daisy": (
        "Hoa cúc", "Daisy",
        "Dạng thường gặp có vòng cánh trắng quanh tâm vàng.",
        "Nhiều giống cúc cảnh thích đất thoát nước tốt.",
        "Hương thơm tùy loài và giống.",
        "Với giống gieo hạt được, chọn nơi sáng và giữ ẩm khi hạt nảy mầm.",
        UNKNOWN_EMBLEM,
    ),
    "dandelion": (
        "Hoa bồ công anh", "Dandelion",
        "Đầu hoa vàng. Khi tạo quả, các túm lông trắng tập hợp thành cụm tròn.",
        "Thích nghi với nhiều loại đất.",
        "Hương hoa thường nhẹ.",
        "Gieo hạt nông ở nơi có ánh sáng. Hạt dễ phát tán theo gió.",
        UNKNOWN_EMBLEM,
    ),
    "iris": (
        "Hoa diên vĩ", "Iris",
        "Hoa thường có ba phần hướng lên và ba phần xòe hoặc rủ xuống.",
        "Diên vĩ râu ưa đất thoát nước. Một số nhóm khác ưa đất ẩm hơn.",
        "Một số giống có hoa thơm.",
        "Với diên vĩ râu, có thể tách thân rễ và trồng ở nơi có nắng.",
        UNKNOWN_EMBLEM,
    ),
    "magnolia": (
        "Hoa mộc lan", "Magnolia",
        "Hoa thường lớn, mọc trên cây gỗ hoặc cây bụi.",
        "Nhiều loài ưa đất giàu hữu cơ, giữ ẩm và thoát nước tốt.",
        "Nhiều loài có hoa thơm, mức độ tùy loài.",
        "Trồng cây giống ở nơi đủ chỗ cho tán và tưới đều khi mới trồng.",
        UNKNOWN_EMBLEM,
    ),
    "poppy": (
        "Hoa anh túc", "Poppy",
        "Nhiều loài có cánh mỏng như giấy và hoa thường mọc đơn.",
        "Nhiều giống hoa cảnh ưa đất thoát nước tốt.",
        "Hương thơm tùy loài.",
        "Tham khảo hướng dẫn dành riêng cho giống hoa cảnh đã xác định.",
        "Anh túc xanh là quốc hoa Bhutan. Nhãn Poppy bao quát nhiều loài.",
    ),
    "sunflower": (
        "Hoa hướng dương", "Sunflower",
        "Đầu hoa có vòng hoa vàng bao quanh phần đĩa ở giữa.",
        "Đất tơi, thoát nước tốt và đủ dinh dưỡng.",
        "Hương thơm thường không nổi bật.",
        "Gieo hạt ở nơi nhiều nắng. Giống cao có thể cần cọc đỡ.",
        UNKNOWN_EMBLEM,
    ),
    "tulip": (
        "Hoa tulip (uất kim hương)", "Tulip",
        "Hoa thường có dáng chiếc chén và nhiều màu tùy giống.",
        "Đất tơi và thoát nước tốt. Củ dễ hỏng nếu bị úng.",
        "Một số giống có hương nhẹ.",
        "Trồng bằng củ. Chọn giống có nhu cầu làm lạnh phù hợp với khí hậu.",
        UNKNOWN_EMBLEM,
    ),
    "black_eyed_susan": (
        "Hoa cúc mắt đen", "Black-eyed Susan",
        "Vòng hoa vàng bao quanh tâm nâu sẫm, thường nhô lên hình nón.",
        "Đất thoát nước tốt. Cây thích nghi với nhiều loại đất.",
        "Hương thơm thường không nổi bật.",
        "Gieo hạt hoặc trồng cây giống ở nơi có nắng.",
        "Là hoa biểu tượng của bang Maryland, Hoa Kỳ.",
    ),
}


def get_flower_info(label):
    words = label.lower().replace("-", " ").replace("_", " ").split()
    return FLOWERS.get("_".join(words))


def identify_for_website(image):
    if image is None:
        return None, "Bạn hãy tải lên một ảnh hoa.", None

    resized = tf.image.resize(image, IMAGE_SIZE)
    print("Bắt đầu chạy mô hình", flush=True)
    scores = model(resized[None, ...], training=False).numpy()[0]
    print("Mô hình đã trả kết quả", flush=True)
    best_index = int(scores.argmax())

    if best_index == OTHER_ID:
        return (
            None,
            "### Không tìm thấy loài hoa phù hợp trong 10 loài được hỗ trợ.",
            None,
        )

    predictions = {}
    for index, (label, score) in enumerate(zip(labels, scores)):
        if index == OTHER_ID:
            continue
        info = get_flower_info(label)
        name = f"{info[0]} ({info[1]})" if info else label
        predictions[name] = float(score)

    best_label = labels[best_index]
    best_score = float(scores[best_index])
    info = get_flower_info(best_label)
    if info is None:
        return predictions, f"### {best_label}\n**Điểm dự đoán:** {best_score:.2%}", best_label

    vietnamese, english, features, soil, scent, planting, emblem = info
    details = (
        f"### {vietnamese}\n"
        f"**Tên tiếng Anh:** {english}\n\n"
        f"**Điểm dự đoán:** {best_score:.2%}\n\n"
        f"- **Đặc điểm:** {features}\n"
        f"- **Đất trồng:** {soil}\n"
        f"- **Hương thơm:** {scent}\n"
        f"- **Cách trồng:** {planting}\n"
        f"- **Quốc hoa hoặc biểu tượng:** {emblem}"
    )
    return predictions, details, best_label





def normalize_text(text):
    text = text.lower().replace("đ", "d")
    text = unicodedata.normalize("NFD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def find_flower_in_question(question):
    for key, info in FLOWERS.items():
        vietnamese, english = info[:2]
        names = (vietnamese.split(" (")[0], english, key)

        for name in names:
            alias = normalize_text(name)
            if alias.startswith("hoa "):
                alias = alias[4:]

            if f" {alias} " in f" {question} ":
                return info

    return None


def answer_flower_question(message, history, identified_label):
    question = normalize_text(message)
    info = find_flower_in_question(question)

    if info is None and identified_label:
        info = get_flower_info(identified_label)

    if info is None:
        return (
            "Bạn muốn hỏi về hoa nào? Hãy nêu tên, ví dụ "
            "**“Hoa hướng dương trồng đất gì?”**, hoặc nhận diện một ảnh trước."
        )

    vietnamese, english, features, soil, scent, planting, emblem = info
    topics = [
        (("dac diem", "hinh dang", "nhan biet", "mau"), "Đặc điểm", features),
        (("dat", "gia the"), "Đất trồng", soil),
        (("huong", "thom", "mui"), "Hương thơm", scent),
        (("cach trong", "gieo", "cham soc", "trong the nao", "trong nhu nao", "trong nhu the nao"), "Cách trồng", planting),
        (("quoc hoa", "bieu tuong", "nuoc nao"), "Quốc hoa hoặc biểu tượng", emblem),
    ]

    selected = [
        (title, answer)
        for keywords, title, answer in topics
        if any(f" {word} " in f" {question} " for word in keywords)
    ]

    if not selected:
        selected = [(title, answer) for _, title, answer in topics]

    details = "\n".join(f"- **{title}:** {answer}" for title, answer in selected)
    return f"**{vietnamese} ({english})**\n\n{details}"


CSS = """
.gradio-container {
    max-width: 1120px !important;
    margin: 0 auto !important;
}
#flower-hero {
    background: linear-gradient(120deg, #173c34, #286650);
    border-radius: 24px;
    padding: 26px 32px;
    margin: 12px 0 20px;
}
#flower-hero h1 {
    color: #ffffff;
    font-size: clamp(28px, 5vw, 44px);
    margin: 0 0 8px;
}
#flower-hero p {
    color: #e4f4e9;
    margin: 0;
    font-size: 16px;
}
#flower-details {
    border-left: 4px solid #59a882;
    border-radius: 12px;
    padding: 12px 16px;
}
"""

theme = gr.themes.Soft(primary_hue="emerald", neutral_hue="slate")
gradio_major = int(gr.__version__.split(".")[0])
styles = {"theme": theme, "css": CSS}

# Gradio 6 nhận theme và CSS ở launch, Gradio 5 nhận ở Blocks.
blocks_options = styles if gradio_major < 6 else {}
launch_options = styles if gradio_major >= 6 else {}

with gr.Blocks(title="Nhận diện 10 loài hoa", **blocks_options) as website:
    identified_flower = gr.State(value=None)

    gr.HTML(
        """
        <header id="flower-hero">
            <h1>Nhận diện 10 loài hoa</h1>
            <p>Tải ảnh để nhận diện, hoặc hỏi về đặc điểm và cách trồng.</p>
        </header>
        """
    )

    with gr.Tab("Nhận diện ảnh"):
        with gr.Row():
            with gr.Column():
                image = gr.Image(
                    type="numpy",
                    image_mode="RGB",
                    sources=["upload"],
                    label="Ảnh hoa của bạn",
                    height=320,
                )
                with gr.Row():
                    identify_button = gr.Button("Nhận diện", variant="primary")
                    clear_button = gr.Button("Xóa ảnh")

            with gr.Column():
                predictions = gr.Label(
                    num_top_classes=3,
                    label="Ba dự đoán hàng đầu",
                )
                details = gr.Markdown(
                    "Tải ảnh lên và bấm **Nhận diện** để xem thông tin về hoa.",
                    elem_id="flower-details",
                )

        identify_button.click(
            fn=identify_for_website,
            inputs=image,
            outputs=[predictions, details, identified_flower],
        )

        clear_button.click(
            fn=lambda: (
                None,
                None,
                "Tải ảnh lên và bấm **Nhận diện** để xem thông tin về hoa.",
                None,
            ),
            outputs=[image, predictions, details, identified_flower],
            queue=False,
        )

    with gr.Tab("Hỏi đáp về hoa"):
        gr.Markdown(
            "Hỏi về một loài hoa theo tên, hoặc hỏi **“Hoa này có thơm không?”** "
            "sau khi nhận diện ảnh."
        )
        chat_options = {"type": "messages"} if gradio_major < 6 else {}
        chat = gr.Chatbot(label="Trợ lý về hoa", height=420, **chat_options)

        with gr.Row():
            question_box = gr.Textbox(
                label="Câu hỏi",
                placeholder="Ví dụ: Hoa hướng dương trồng như nào?",
                scale=5,
            )
            send_button = gr.Button("Gửi", variant="primary", scale=1)

        def send_question(message, chat_history, identified_label):
            message = (message or "").strip()
            chat_history = chat_history or []
            if not message:
                return chat_history, ""

            reply = answer_flower_question(message, chat_history, identified_label)
            return chat_history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            ], ""

        send_button.click(
            fn=send_question,
            inputs=[question_box, chat, identified_flower],
            outputs=[chat, question_box],
        )
        question_box.submit(
            fn=send_question,
            inputs=[question_box, chat, identified_flower],
            outputs=[chat, question_box],
        )


if __name__ == "__main__":
    hosted_port = os.environ.get("PORT")
    website.queue(default_concurrency_limit=1, max_size=30).launch(
        server_name="0.0.0.0" if hosted_port else "127.0.0.1",
        server_port=int(hosted_port or "7860"),
        share=os.environ.get("FLOWER_SHARE") == "1" and not hosted_port,
        **launch_options,
    )
