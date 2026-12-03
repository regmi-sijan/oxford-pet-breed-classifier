import streamlit as st
from PIL import Image

from model import BREEDS, CHECKPOINT, DATA, load_classifier, open_photo, predict
from pet_detector import CHECKPOINT as DETECTOR_CHECKPOINT
from pet_detector import contains_pet, load_detector


st.set_page_config(page_title="Pet breed classifier", page_icon=":material/pets:")
st.title("Pet breed classifier")
st.markdown(f"Upload a photo of one cat or dog to see the top three predictions across {len(BREEDS)} breeds.")
with st.expander(f"See all {len(BREEDS)} supported breeds"):
    st.write(", ".join(BREEDS))


@st.cache_resource(max_entries=1, show_spinner="Loading the classifier…")
def cached_classifier(checkpoint_version):
    return load_classifier()


@st.cache_resource(max_entries=1, show_spinner="Loading the cat and dog detector…")
def cached_detector():
    return load_detector()


if not CHECKPOINT.is_file():
    st.info("Train the classifier from the project folder to enable predictions.")
    st.code("python train.py", language="bash")
    st.stop()

uploaded = st.file_uploader("Pet photo", type=["jpg", "jpeg", "png", "webp"], max_upload_size=10)
model, evaluation = cached_classifier(CHECKPOINT.stat().st_mtime_ns)
photo_source = uploaded
example = None

if uploaded is None:
    examples = [row for row in evaluation["mistakes"] if (DATA / "images" / row["image"]).is_file()][:5]
    if examples:
        selection = st.selectbox(
            "Or try a misclassified photo from the test set",
            options=range(len(examples)),
            index=None,
            format_func=lambda index: f"{examples[index]['actual']} · {examples[index]['image']}",
        )
        if selection is not None:
            example = examples[selection]
            photo_source = DATA / "images" / example["image"]

if photo_source is not None:
    try:
        photo = open_photo(photo_source)
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("This photo could not be opened. Try a smaller JPG, PNG, or WebP file.")
    else:
        st.image(photo, width=520, alt="Photo selected for breed prediction")
        if example:
            st.caption(f"Dataset label · {example['actual']}")
        if uploaded is not None and not DETECTOR_CHECKPOINT.is_file():
            st.error("The cat and dog detector needs its model weights before uploads can be classified.")
            st.code("python -m pet_detector", language="bash")
        elif uploaded is not None and not contains_pet(cached_detector(), photo):
            st.warning("No cat or dog detected. If there’s a pet in the photo, try a clearer or closer shot.")
        else:
            with st.container(border=True):
                st.subheader("Top predictions")
                for breed, score in predict(model, photo):
                    st.progress(score, text=f"{breed} · {score:.1%}")
                st.caption("Scores are relative to the supported breeds. Other cat or dog breeds can still receive high scores.")

with st.expander("Official test results"):
    correct, total = evaluation["correct"], evaluation["total"]
    top_three = evaluation["top_three_correct"]
    top_one_column, top_three_column = st.columns(2)
    top_one_column.metric("Top-1 accuracy", f"{correct / total:.1%}")
    top_three_column.metric("Top-3 accuracy", f"{top_three / total:.1%}")
    st.caption(f"The correct breed ranked first for {correct:,} of {total:,} Oxford-IIIT Pet test photos "
               f"and appeared in the top three for {top_three:,}.")
