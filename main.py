from torchvision.models import resnet152, ResNet152_Weights
from torchvision.models import resnet101, ResNet101_Weights
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models import resnet34, ResNet34_Weights
from torchvision.models import resnet18, ResNet18_Weights
from PIL import Image
import requests


class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    END = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'


def recognition(weights_f, model_f, size):
    model_f.eval()

    preprocess = weights_f.transforms()

    batch = preprocess(img).unsqueeze(0)

    prediction = model_f(batch).squeeze(0).softmax(0)
    class_id = prediction.argmax().item()
    score = prediction[class_id].item()
    category_name = weights_f.meta["categories"][class_id]
    if size is not None:
        print(size, end="\t\t")
    print(Colors.CYAN + f"{category_name}: {100 * score:.1f}%" + Colors.END)


response = requests.get(input("Enter URL: "), stream=True)
img = Image.open(response.raw)
# img = read_image(urlImg)

weightSize = input("Choose a weight: ").lower()
match weightSize:
    case "152":
        weights = ResNet152_Weights.DEFAULT
        model = resnet152(weights=weights)
        recognition(weights, model, None)
    case "101":
        weights = ResNet101_Weights.DEFAULT
        model = resnet101(weights=weights)
        recognition(weights, model, None)
    case "50":
        weights = ResNet50_Weights.DEFAULT
        model = resnet50(weights=weights)
        recognition(weights, model, None)
    case "34":
        weights = ResNet34_Weights.DEFAULT
        model = resnet34(weights=weights)
        recognition(weights, model, None)
    case "18":
        weights = ResNet18_Weights.DEFAULT
        model = resnet18(weights=weights)
        recognition(weights, model, None)
    case "all":
        recognition(ResNet152_Weights.DEFAULT, resnet152(weights=ResNet152_Weights.DEFAULT), "152")
        recognition(ResNet101_Weights.DEFAULT, resnet101(weights=ResNet101_Weights.DEFAULT), "101")
        recognition(ResNet50_Weights.DEFAULT, resnet50(weights=ResNet50_Weights.DEFAULT), "50")
        recognition(ResNet34_Weights.DEFAULT, resnet34(weights=ResNet34_Weights.DEFAULT), "34")
        recognition(ResNet18_Weights.DEFAULT, resnet18(weights=ResNet18_Weights.DEFAULT), "18")
    case _:
        print(Colors.WARNING + "WARNING: no weight of size", weightSize, "was found."
            "\nDefaulting to size 18V1" + Colors.END)
        weights = ResNet18_Weights.IMAGENET1K_V1
        model = resnet18(weights=weights)
