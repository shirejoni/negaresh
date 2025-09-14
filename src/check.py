import pandas as pd
import re

# Load CSV file
df = pd.read_csv("./datasets/ensani/ensani.csv")  # replace with your CSV file path

# Function to check if text has any English word
def has_english_word(text):
    if pd.isna(text):
        return False
    return bool(re.search(r"\b[a-zA-Z]+\b", str(text)))

# Apply function to a specific column (e.g., "text")
df["has_english"] = df["text"].apply(has_english_word)

# Count rows that don't have English words
no_english_count = (df["has_english"] == False).sum()

print(f"Number of texts without English words: {no_english_count}/{len(df)}")

# Filter rows that do NOT have English words
no_english_df = df[df["has_english"] == False]

# Write these rows to a new CSV file
no_english_df.to_csv("./datasets/ensani/no_english_texts.csv", index=False)
print("Done!")

"""

                هدف: هدف پژوهش حاضر کشف نظام معنایی زنان مصرف کننده مواد مخدر درباره موانع درمان وابستگی به مواد و درمان کم دوام بود. روش: روش این پژوهش کیفی و از نوع نظریه گراندد تئوری بود. جامعه ی آماری پژوهش حاضر شامل زنان مصرف کننده مواد مخدر در شهر کرمانشاه بود که 15 نفر از آن ها با روش نمونه گیری هدفمند انتخاب شدند. برای جمع آوری داده ها از مصاحبه عمیق و نیمه ساختاریافته استفاده شد. همزمان با جمع آوری داده ها، کدگذاری و تحلیل در سه مرحله کدگذاری باز، محوری، و انتخابی انجام پذیرفت. یافته ها: سه مقوله اصلی شامل نارسایی حمایت رسمی، فقدان بستر توسعه خدمات درمان، و ترس از رویدادهای سخت زندگی به دست آمد که مقوله های اصلی از 16 مقوله فرعی شامل فقدان برنامه مراقبت از کودک، عادی انگاری خدمات بارداری، محدودیت جابجایی، انعطاف ناپذیری برنامه های درمان، ظرفیت محدود مراکز، عدم تحمل وقفه، جدایی تعاملاتی، نارسایی آموزش، عدم قدرت تصمیم گیری، آگاهی محدود از اختلاف جنسیتی، تعمیم پذیری اعتیاد مردان به زنان، ترس از دست دادن حضانت فرزند، شرم و ننگ، ترس از تنهایی، ترس از عود، و بی ارادگی تشکیل شد. نتیجه گیری: بر اساس نتایج، شرایط کنونی درمان برای زنان مناسب نیست. بنابراین، تغییر نگرش مردم نسبت به بیمار بودن زنان مصرف کننده مواد و اصلاح پذیری آنان، توجه به زنان به عنوان عنصری کارآمد در هنگام تدوین برنامه جامع درمانی، تلاش برای ایجاد محیط مساعد خانواده برای فرد مصرف کننده بعد از درمان، تلاش در جهت افزایش سطح آگاهی نسبت به درمان زنان، ایجاد مراکز درمانی دولتی برای افراد وابسته به مواد، و تلاش در جهت مشروعیت بخشی به درمان زنان مصرف کننده مواد باید مدنظر قرار گیرد.            
"""

