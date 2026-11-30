"""Local research frontend. Run python app.py --help for checkpoint options."""
import argparse
import os

os.environ.setdefault('GRADIO_ANALYTICS_ENABLED', 'False')

from lesionspeak.inference import Predictor, SEQUENCES, prepare_mri


def create_app(predictor):
    import gradio as gr

    def preview(path):
        if not path:
            return None, '', '', '', ''
        try:
            return prepare_mri(path)[0], '', '', '', 'Ready'
        except ValueError as error:
            raise gr.Error(str(error)) from error

    def generate(path, sequence):
        if not path:
            raise gr.Error('Upload a 3D NIfTI MRI first.')
        try:
            montage, result = predictor.predict(path, sequence)
        except (ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from error
        status = 'A generation reached its token limit; inspect the output.' if result['token_cap_reached'] else 'Complete'
        return montage, result['hemisphere'], result['compartments'], result['finding'], status

    with gr.Blocks(title='LesionSpeak', analytics_enabled=False, delete_cache=(300, 3600)) as demo:
        gr.Markdown(f'# LesionSpeak\nBrain MRI finding generation · Aux-LA-VT · training seed {predictor.seed}')
        gr.Markdown('Upload one authorized, deidentified 3D MRI and select its acquisition sequence. '
                    'The model predicts hemisphere and compartments before generating a finding. '
                    '**Research use only. Outputs are not clinically validated.**')
        with gr.Row():
            with gr.Column():
                upload = gr.File(label='MRI volume (.nii or .nii.gz)', type='filepath', file_count='single')
                sequence = gr.Dropdown(choices=[(label, code) for code, label in SEQUENCES.items()],
                                       value='t2f', label='MRI sequence')
                run = gr.Button('Generate finding', variant='primary')
                status = gr.Textbox(label='Status', interactive=False)
                gr.Markdown('Inference runs on this machine. The first run downloads model weights if needed. '
                            'Uploads are temporarily cached locally; expired cache files are removed after one hour '
                            'while the app is running. No public share link is created.')
            with gr.Column():
                montage = gr.Image(label='MRI-only montage · superior to inferior', type='pil', interactive=False)
                side = gr.Textbox(label='Predicted hemisphere', interactive=False)
                compartments = gr.Textbox(label='Predicted compartments', interactive=False)
                finding = gr.Textbox(label='Generated finding', lines=5, interactive=False)
        upload.change(preview, [upload], [montage, side, compartments, finding, status],
                      api_name='preview', concurrency_limit=1)
        sequence.change(lambda: ('', '', '', 'Ready'), [], [side, compartments, finding, status], api_name=False)
        run.click(generate, [upload, sequence], [montage, side, compartments, finding, status],
                  api_name='generate', concurrency_limit=1)
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, choices=[42, 43, 44], default=42)
    parser.add_argument('--adapter', help='Selected local adapter directory; otherwise use the published checkpoint')
    parser.add_argument('--base', help='Local LLaVA-v1.5-7B directory; otherwise download the pinned base')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--port', type=int, default=7860)
    args = parser.parse_args()
    demo = create_app(Predictor(args.seed, args.adapter, args.base, args.device))
    demo.queue(max_size=4).launch(server_name='127.0.0.1', server_port=args.port,
                               share=False, show_error=False, max_file_size='512mb')


if __name__ == '__main__':
    main()
