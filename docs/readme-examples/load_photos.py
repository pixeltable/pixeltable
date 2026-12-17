from photos import Photos, TableModel

TableModel.bind_all('photos')
# photos.csv has the columns image (an image URL, such as an s3:// URL) and label (an integer from 0 to 9)
Photos.insert('photos.csv', source_format='csv')
