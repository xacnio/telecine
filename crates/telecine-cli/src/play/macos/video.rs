//! Pictures in the window: turned to BGRA at the size they show, made a
//! CGImage, and set as the contents of the view's layer on the main thread;
//! subtitles go in a text layer over the picture's bottom, over a layer with
//! their black edge, or in a layer of their own where a picture subtitle is
//! placed.

use std::ffi::c_void;
use std::sync::Mutex;

use dispatch2::DispatchQueue;
use objc2::rc::{autoreleasepool, Allocated, Retained};
use objc2::runtime::AnyObject;
use objc2::{class, msg_send};
use objc2_core_foundation::{CGFloat, CGPoint, CGRect, CGSize};
use objc2_foundation::NSString;
use telecine::{DecodedFrame, FrameReader, VideoCodec, VideoDecoder};

use super::super::video::{fit, shown_width};
use super::super::{premultiplied, Subtitle};
use super::ffi::*;
use super::View;
use crate::Result;

/// The picture's layer and the subtitles' layers over it.
#[derive(Clone)]
pub struct Layers {
    video: *mut AnyObject,
    text: *mut AnyObject,
    /// The text's letters stroked black, under `text`.
    edge: *mut AnyObject,
    picture: *mut AnyObject,
}

// SAFETY: The layers are only touched on the main thread; other threads
// carry the pointers there.
unsafe impl Send for Layers {}

impl Layers {
    /// Makes the layers and gives them to `view`, which then hosts them.
    ///
    /// # Safety
    /// On the main thread, with `window` the view's window.
    pub(super) unsafe fn new(view: &View, window: &AnyObject) -> Self {
        // SAFETY: Core Animation and AppKit calls with the types their
        // headers give; the colours are released once the layers hold them.
        unsafe {
            let black = CGColorCreateGenericRGB(0.0, 0.0, 0.0, 1.0);
            let white = CGColorCreateGenericRGB(1.0, 1.0, 1.0, 1.0);
            let scale: CGFloat = msg_send![window, backingScaleFactor];
            let video: Retained<AnyObject> = msg_send![class!(CALayer), layer];
            let _: () = msg_send![&*video, setBackgroundColor: black.cast_const()];
            let gravity = NSString::from_str("resizeAspect");
            let _: () = msg_send![&*video, setContentsGravity: &*gravity];
            let center = NSString::from_str("center");
            let [text, edge] = [(); 2].map(|_| {
                let layer: Retained<AnyObject> = msg_send![class!(CATextLayer), layer];
                let _: () = msg_send![&*layer, setAlignmentMode: &*center];
                let _: () = msg_send![&*layer, setWrapped: true];
                let _: () = msg_send![&*layer, setContentsScale: scale];
                let _: () = msg_send![&*layer, setHidden: true];
                layer
            });
            let _: () = msg_send![&*text, setForegroundColor: white.cast_const()];
            let picture: Retained<AnyObject> = msg_send![class!(CALayer), layer];
            let _: () = msg_send![&*picture, setHidden: true];
            let _: () = msg_send![&*video, addSublayer: &*picture];
            let _: () = msg_send![&*video, addSublayer: &*edge];
            let _: () = msg_send![&*video, addSublayer: &*text];
            let _: () = msg_send![view, setLayer: &*video];
            let _: () = msg_send![view, setWantsLayer: true];
            CGColorRelease(black);
            CGColorRelease(white);
            // The view holds them as long as the window lives, which is
            // as long as the player runs.
            Self {
                video: Retained::into_raw(video),
                text: Retained::into_raw(text),
                edge: Retained::into_raw(edge),
                picture: Retained::into_raw(picture),
            }
        }
    }
}

/// The newest picture for the main thread to show.
struct Picture {
    image: CGImageRef,
    size: (u32, u32),
    text: Option<String>,
    /// A picture subtitle and its place as parts of the picture's width
    /// and height, from the top left.
    overlay: Option<(CGImageRef, (f64, f64, f64, f64))>,
    layers: Layers,
}

impl Picture {
    /// Lets go of the images.
    ///
    /// # Safety
    /// Once, for images made by the painter.
    unsafe fn release(&self) {
        // SAFETY: As the caller promises.
        unsafe {
            CGImageRelease(self.image);
            if let Some((overlay, _)) = self.overlay {
                CGImageRelease(overlay);
            }
        }
    }
}

// SAFETY: The image is handed over whole, released by whoever takes it.
unsafe impl Send for Picture {}

static LATEST: Mutex<Option<Picture>> = Mutex::new(None);

pub struct Painter {
    layers: Layers,
    size: (u32, u32),
    reader: FrameReader,
    space: *mut c_void,
}

// SAFETY: The colour space is immutable and only used by the painter.
unsafe impl Send for Painter {}

impl super::super::Painter for Painter {
    type Target = Layers;

    fn new(layers: Layers, size: (u32, u32)) -> Result<Self> {
        // SAFETY: A named colour space, released in `drop`.
        let space = unsafe { CGColorSpaceCreateWithName(kCGColorSpaceSRGB) };
        if space.is_null() {
            return Err("no sRGB colour space".into());
        }
        Ok(Self { layers, size, reader: FrameReader::new(), space })
    }

    fn decoder(&self, codec: VideoCodec) -> Result<VideoDecoder> {
        Ok(VideoDecoder::new(codec)?)
    }

    fn resize(&mut self, size: (u32, u32)) -> Result<()> {
        if size.0 > 0 && size.1 > 0 {
            self.size = size;
        }
        Ok(())
    }

    fn draw(&mut self, frame: &DecodedFrame, subtitle: Option<Subtitle<'_>>) -> Result<()> {
        let (_, _, w, h) = fit(shown_width(frame.width, frame.sample_aspect), frame.height, self.size.0, self.size.1);
        if w == 0 || h == 0 {
            return Ok(());
        }
        let pixels = self.reader.bgra(frame, w, h)?;
        // SAFETY: CoreFoundation and CoreGraphics calls with valid
        // arguments; the image holds its own copy of the pixels.
        let image = unsafe {
            let data = CFDataCreate(std::ptr::null(), pixels.as_ptr(), (w * h * 4) as isize);
            let provider = CGDataProviderCreateWithCFData(data);
            CFRelease(data);
            let info = kCGBitmapByteOrder32Little | kCGImageAlphaNoneSkipFirst;
            let image = CGImageCreate(w as usize, h as usize, 8, 32, w as usize * 4, self.space, info, provider, std::ptr::null(), true, 0);
            CGDataProviderRelease(provider);
            image
        };
        if image.is_null() {
            return Err("CoreGraphics made no image".into());
        }
        let text = match subtitle {
            Some(Subtitle::Text(text)) => Some(text.to_owned()),
            _ => None,
        };
        let overlay = match subtitle {
            Some(Subtitle::Picture { piece, size }) => {
                let pixels = premultiplied(&piece.picture.pixels);
                let (pw, ph) = (piece.picture.width as usize, piece.picture.height as usize);
                // SAFETY: As for the picture.
                let overlay = unsafe {
                    let data = CFDataCreate(std::ptr::null(), pixels.as_ptr(), pixels.len() as isize);
                    let provider = CGDataProviderCreateWithCFData(data);
                    CFRelease(data);
                    let info = kCGBitmapByteOrder32Little | kCGImageAlphaPremultipliedFirst;
                    let image = CGImageCreate(pw, ph, 8, 32, pw * 4, self.space, info, provider, std::ptr::null(), true, 0);
                    CGDataProviderRelease(provider);
                    image
                };
                (!overlay.is_null()).then(|| (overlay, Subtitle::place(piece, size, (0.0, 0.0, 1.0, 1.0))))
            }
            _ => None,
        };
        let picture = Picture { image, size: (w, h), text, overlay, layers: self.layers.clone() };
        match LATEST.lock().unwrap().replace(picture) {
            // Not shown yet: the main thread takes the newer one instead.
            // SAFETY: Made here, released once.
            Some(older) => unsafe { older.release() },
            None => DispatchQueue::main().exec_async(show),
        }
        Ok(())
    }
}

impl Drop for Painter {
    fn drop(&mut self) {
        // SAFETY: Made in `new`, released once.
        unsafe { CGColorSpaceRelease(self.space) };
    }
}

/// Shows the newest picture, on the main thread.
fn show() {
    let Some(picture) = LATEST.lock().unwrap().take() else { return };
    autoreleasepool(|_| {
        // SAFETY: Core Animation and AppKit calls on the main thread, where
        // the layers live, with the types their headers give.
        unsafe {
            let (video, text, layer) = (&*picture.layers.video, &*picture.layers.text, &*picture.layers.picture);
            let edge = &*picture.layers.edge;
            let _: () = msg_send![class!(CATransaction), begin];
            let _: () = msg_send![class!(CATransaction), setDisableActions: true];
            let _: () = msg_send![video, setContents: picture.image.cast::<AnyObject>().cast_const()];
            match &picture.text {
                None => {
                    let _: () = msg_send![text, setHidden: true];
                    let _: () = msg_send![edge, setHidden: true];
                }
                Some(words) => {
                    let bounds: CGRect = msg_send![video, bounds];
                    let area = shown(picture.size, bounds.size);
                    let size = (area.size.height * 0.055).clamp(14.0, 96.0).round();
                    let font: Retained<AnyObject> = msg_send![class!(NSFont), boldSystemFontOfSize: size];
                    let string = NSString::from_str(words);
                    let key = NSString::from_str("NSFont");
                    let attributes: Retained<AnyObject> = msg_send![class!(NSDictionary), dictionaryWithObject: &*font, forKey: &*key];
                    let width = area.size.width * 0.9;
                    let room = CGSize::new(width, 100_000.0);
                    // NSStringDrawingUsesLineFragmentOrigin: the height of
                    // every line, not of one.
                    let measured: CGRect = msg_send![&*string, boundingRectWithSize: room, options: 1isize, attributes: &*attributes];
                    let place = CGRect::new(
                        CGPoint::new(area.origin.x + area.size.width * 0.05, area.origin.y + area.size.height * 0.05),
                        CGSize::new(width, measured.size.height.ceil() + 2.0),
                    );
                    let font_ref: *const c_void = (&*font as *const AnyObject).cast();
                    let _: () = msg_send![text, setFont: font_ref];
                    let _: () = msg_send![text, setFontSize: size];
                    let _: () = msg_send![text, setString: &*string];
                    let _: () = msg_send![text, setFrame: place];
                    let _: () = msg_send![text, setHidden: false];
                    let stroked = stroked(&string, &font, size);
                    let _: () = msg_send![edge, setString: &*stroked];
                    let _: () = msg_send![edge, setFrame: place];
                    let _: () = msg_send![edge, setHidden: false];
                }
            }
            match picture.overlay {
                None => {
                    let _: () = msg_send![layer, setHidden: true];
                }
                Some((image, (x, y, w, h))) => {
                    let bounds: CGRect = msg_send![video, bounds];
                    let area = shown(picture.size, bounds.size);
                    let (aw, ah) = (area.size.width, area.size.height);
                    let place = CGRect::new(
                        CGPoint::new(area.origin.x + x * aw, area.origin.y + (1.0 - y - h) * ah),
                        CGSize::new(w * aw, h * ah),
                    );
                    let _: () = msg_send![layer, setContents: image.cast::<AnyObject>().cast_const()];
                    let _: () = msg_send![layer, setFrame: place];
                    let _: () = msg_send![layer, setHidden: false];
                }
            }
            let _: () = msg_send![class!(CATransaction), commit];
            picture.release();
        }
    });
}

/// `string` in `font` as black strokes round the letters, as wide outside
/// them as the Linux player's edge: a sixteenth of the size, 1 to 4 points.
///
/// # Safety
/// On the main thread, with `font` an `NSFont`.
unsafe fn stroked(string: &NSString, font: &AnyObject, size: CGFloat) -> Retained<AnyObject> {
    // SAFETY: Foundation, CoreGraphics and CoreText calls with the types
    // their headers give; the attributes hold what is released here.
    unsafe {
        let edge = (size / 16.0).clamp(1.0, 4.0);
        // Percent of the font size, centred on the outline; positive strokes only.
        let width: Retained<AnyObject> = msg_send![class!(NSNumber), numberWithDouble: 200.0 * edge / size];
        let black = CGColorCreateGenericRGB(0.0, 0.0, 0.0, 1.0);
        // Centred lines like the text layer's, whether or not the layer
        // aligns attributed strings itself.
        let center = kCTTextAlignmentCenter;
        let setting = CTParagraphStyleSetting {
            spec: kCTParagraphStyleSpecifierAlignment,
            value_size: 1,
            value: (&raw const center).cast(),
        };
        let paragraph = CTParagraphStyleCreate(&setting, 1);
        let attributes: Retained<AnyObject> = msg_send![class!(NSMutableDictionary), dictionary];
        let values: [(*const c_void, *const AnyObject); 4] = [
            (kCTFontAttributeName, font),
            (kCTStrokeWidthAttributeName, &*width),
            (kCTStrokeColorAttributeName, black.cast::<AnyObject>().cast_const()),
            (kCTParagraphStyleAttributeName, paragraph.cast()),
        ];
        for (key, value) in values {
            let key = &*key.cast::<AnyObject>();
            let _: () = msg_send![&*attributes, setObject: &*value, forKey: key];
        }
        CGColorRelease(black);
        CFRelease(paragraph);
        let stroked: Allocated<AnyObject> = msg_send![class!(NSAttributedString), alloc];
        msg_send![stroked, initWithString: string, attributes: &*attributes]
    }
}

/// Where a picture `size` big shows in a layer `bounds` big, fitted and
/// centred, in the layer's points. The origin is at the bottom left.
fn shown(size: (u32, u32), bounds: CGSize) -> CGRect {
    let (w, h) = (size.0.max(1) as CGFloat, size.1.max(1) as CGFloat);
    // The side that limits the fit takes the layer's size exactly.
    let (w, h) = if bounds.width * h <= bounds.height * w {
        (bounds.width, h * bounds.width / w)
    } else {
        (w * bounds.height / h, bounds.height)
    };
    CGRect::new(CGPoint::new((bounds.width - w) / 2.0, (bounds.height - h) / 2.0), CGSize::new(w, h))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn places_pictures() {
        let area = shown((1920, 1080), CGSize::new(1000.0, 1000.0));
        assert_eq!((area.origin.x, area.origin.y, area.size.width, area.size.height), (0.0, 218.75, 1000.0, 562.5));
    }
}
